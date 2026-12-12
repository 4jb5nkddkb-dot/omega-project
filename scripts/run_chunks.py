#!/usr/bin/env python3
"""多块连跑自动化驱动：第 16 块验证 + 后续 3~5 块连跑，一节 Kaggle 提交跑完。

用法（Kaggle 精简本里，一节提交只跑这一格；第 16 块验证先用 --chunks 1）：
    python3 scripts/run_chunks.py \
        --start ./generalist3_d1024_s4200.pt --start-step 4200 \
        --chunks 1 --gate-at 15000 --config configs/train_default.yaml

    验证通过后，同一格把 --chunks 改成 5，就是一节 5 块连跑。

每块固定 30,000 步，分两段跑，中间设门（第 15,000 步）：
  前半段：--init <上一块> --steps 15000 --total-steps 30000（cosine 按 30000 步走，
      不是 15000 步就走完；后半段 --resume 续跑，曲线不断）。
  门：读前半段的 loss CSV（窗口均值比单点，见“门限说明”）+ 在
      step-15000 的 _last.pt 上跑 q_probe --adversarial。
      loss 门或对抗门不过 -> 打印 GATE FAIL，exit 3，
      不跑后半段，不建数据集，不浪费额度。
  后半段（门过了才跑）：--resume <_last.pt>，省略 --steps，自动跑满剩余步数。
  块末评测：q_probe + loop + causal_probe + diag_q3_steps（能加
      --adversarial 的都加），结果写进 chunk_ledger.jsonl。
  落盘：最终 .pt 拷到 <work>/checkpoints_out/ 并 sha256 核对；做成固定
      数据集（kaggle datasets create，标题被占就自动加 -v2/-v3 重试；
      建失败只警告、不杀整节——检查点已在 Output 里）。

护栏（沿用既定规矩，不改）：
  - 产品换代仍要环 12/12：这里只记录环分，不自动换产品。
  - 底座检查点必须先 sha256 核对过（笔记本第 5 格做，本驱动只认
    --start 给的本地文件，不再重复核对）。
  - 跑完先落盘再停：每块的最终 .pt + 台账 + 日志都在输出目录里。
  - 磁盘：每块开始前查剩余空间，不够直接报错停（< 5 GB，或不够
    剩下的块 + 2.5 GB 缓冲）。
  - 幂等重跑：台账里已有 done 且最终 .pt 还在的块直接跳过——
    笔记本崩了重提不会重训已跑完的块。
  - 训练配方：30,000 步，batch 8，seq 128，cosine，
    save_every 100，seed 7，lr 3e-4，全套形状参数，不开 AMP。
    （2026-12-10 用户定：每块的量加 100 倍，2 块/天；原 300 步/块、
    save_every 10 是第 15 块的旧配方。）

门限说明（没有拍脑袋的绝对数）：
  - loss 门（2026-12-10 修订，第 16 块 V1 诊断）：loss 单点噪声大
    （V1 的 11 个记录点在 2.27–3.98 震荡，单点标准差约 0.55），
    单点比单点近乎抛硬币；开局均值还被第 1 步暖机点（1.77）拉低。
    改为窗口均值比窗口均值：开局取第 2–4 个记录点（去掉 step 1），
    门控取最后 3 个记录点，容差 +0.5（按观测噪声定：3 点均值的
    标准差约 0.32，+0.5 约 1.1 个标准差，拦的是明显变差不是抖动）。
    V1 的数按新规则算：开局 2.9373，门控 3.3173，差 +0.38 < 0.5，
    通过。--gate-loss-tol 可再放宽。
  - 对抗门：step-15000 对抗有效分 >= --gate-adv-min（默认 1，即至少
    答对一对真读字段的题，赢过得 0 分的模板替身）。s4200/s4500 的
    对抗分从没测过，所以第 16 块没有“不比上一块差”可比；从第 17 块
    起，门再加一条：对抗有效分不得低于上一块的块末对抗分（台账里有）。
    2026-12-11 修订（第 19 块诊断）：被比的是半程 15,000 步的分，
    基线是上一块块末 30,000 步的分，口径不对等——少训一半步数、
    贴着天花板（16/17）时低 1 分属预期抖动，第 19 块半程 15 就
    这么被拦的。加容差 --gate-adv-tol（默认 1）：低于块末超过
    容差才停，真退步 2 分仍拦。台账 gate 记 tol 与 prev_adv 可审计。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# --- 既定配方（2026-12-10 用户定：每块 30,000 步，2 块/天） ------------
STEPS_PER_CHUNK = 30000
BATCH = 8
SEQ = 128
LR = 0.0003
SEED = 7
SAVE_EVERY = 100          # 30,000 步的块：每 100 步存一次断点（300 次/块；
                          # save_every 10 会写 3000 次 1 GB，I/O 顶不住；
                          # 中断最多丢 100 步，约 2 分钟）
SHAPE_FLAGS = ["--d_model", "1024", "--n_blocks", "4",
               "--n_heads", "16", "--n_kv_heads", "8"]
MIN_FREE_GB = 5.0          # 单块最低剩余空间（第 15 块本子的规矩）
BUFFER_GB = 2.5            # 除剩下的块之外再留的缓冲
CKPT_GB = 1.1              # 每块最终 .pt 约 1.03 GB，按 1.1 算
GATE_FAIL_EXIT = 3


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1 << 30)


def run_stream(cmd, log_path: Path | None = None, check: bool = True):
    """跑一条命令，输出实时打到终端，同时写进日志文件。返回 (exit, 全文)。"""
    print(f"$ {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    lines = []
    log_f = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        for line in proc.stdout:
            lines.append(line)
            print(line, end="", flush=True)
            if log_f:
                log_f.write(line)
                log_f.flush()
    finally:
        if log_f:
            log_f.close()
    proc.wait()
    if check and proc.returncode != 0:
        raise RuntimeError(f"命令失败 exit={proc.returncode}: "
                           f"{' '.join(str(c) for c in cmd[:4])}...")
    return proc.returncode, "".join(lines)


# --- 评测输出解析（只认评测脚本自己打印的汇总行） -------------------------

def parse_total(text: str):
    """'TOTAL: 15/17' -> (15, 17)；没找到返回 (None, None)。"""
    m = re.search(r"TOTAL:\s*(\d+)\s*/\s*(\d+)", text)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def parse_adversarial(text: str):
    """'ADVERSARIAL: 3/17 (传统 15/17，无效 2 题)' -> (3, 17, 2)。"""
    m = re.search(r"ADVERSARIAL:\s*(\d+)\s*/\s*(\d+).*?无效\s*(\d+)", text)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None, None, None


def parse_causal(text: str):
    """'Q0 跟上移动：7/7 步答对' + '到达叙述无矛盾：5/5 次'。"""
    q0 = re.search(r"Q0 跟上移动：\s*(\d+)\s*/\s*(\d+)", text)
    arr = re.search(r"到达叙述无矛盾：\s*(\d+)\s*/\s*(\d+)", text)
    return ((int(q0.group(1)), int(q0.group(2))) if q0 else (None, None),
            (int(arr.group(1)), int(arr.group(2))) if arr else (None, None))


def parse_diag_q3(text: str):
    """'取经路: 白天 8/16，夜晚 0/16，总计 8/32' 各行 + 总计。"""
    out = {}
    for m in re.finditer(r"(\S+): 白天\s*(\d+)/(\d+)，夜晚\s*(\d+)/(\d+)，"
                         r"总计\s*(\d+)/(\d+)", text):
        out[m.group(1)] = {
            "day": (int(m.group(2)), int(m.group(3))),
            "night": (int(m.group(4)), int(m.group(5))),
            "total": (int(m.group(6)), int(m.group(7))),
        }
    return out


def read_loss_csv(path: Path):
    """读训练 CSV，返回 [(step, loss), ...]（按 step 排好序）。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                rows.append((int(row["step"]), float(row["train_loss"])))
            except (KeyError, ValueError):
                continue
    rows.sort()
    return rows


def gate_loss_check(rows, gate_at: int, tol: float):
    """loss 门：窗口均值比窗口均值（2026-12-10 修订）。

    rows 是 [(step, loss), ...]（已按 step 排序）；只看 step <= gate_at
    的行。开局取第 2–4 个记录点（去掉 step 1 暖机点），门控取最后 3 个
    记录点；门控均值 > 开局均值 + tol 才判失败。
    返回 (opening, loss_gate, passed)。记录点不足 4 个就报错——
    宁可停下来，也不用一两个点猜。
    """
    gate_rows = [r for r in rows if r[0] <= gate_at]
    if len(gate_rows) < 4:
        raise RuntimeError(f"loss CSV 只有 {len(gate_rows)} 行，无法判断开局，停止")
    opening = sum(loss for _, loss in gate_rows[1:4]) / 3.0
    loss_gate = sum(loss for _, loss in gate_rows[-3:]) / 3.0
    return opening, loss_gate, loss_gate <= opening + tol


def adv_regress_fail(adv_gate, prev_adv, tol, enabled=True):
    """不退步门判定：半程对抗分低于上一块块末超过 tol 才算退步。

    半程（15,000 步）对块末（30,000 步）口径不对等：少训一半步数，
    贴着天花板时低 1 分属预期抖动（第 19 块半程 15 对第 18 块块末
    16 被拦，2026-12-11 用户定容差默认 1）。真退步 2 分仍拦。
    返回失败原因文案；通过或不适用（关门/无基线/没跑出分）返回 None。
    """
    if not enabled or prev_adv is None or adv_gate is None:
        return None
    if adv_gate < prev_adv - tol:
        return (f"对抗有效分 {adv_gate} 低于上一块块末 {prev_adv} "
                f"超过容差 {tol}（半程对块末，不许真退步）")
    return None


# --- 训练 / 评测 / 数据集 -------------------------------------------------

def train_half(args, *, init=None, resume=None, steps, out_ckpt: Path,
               log_csv: Path, run_log: Path):
    cmd = [sys.executable, "scripts/train.py",
           "--config", args.config,
           "--out", str(out_ckpt),
           "--d_model", "1024", "--n_blocks", "4",
           "--n_heads", "16", "--n_kv_heads", "8",
           "--lr", str(LR), "--batch", str(BATCH), "--seq", str(SEQ),
           "--seed", str(SEED), "--save-every", str(SAVE_EVERY),
           "--log-csv", str(log_csv)]
    if steps is not None:  # 续跑必须省略 --steps，由 trainer 自动算剩余步数
        cmd += ["--steps", str(steps)]
    if init is not None:
        cmd += ["--init", str(init), "--total-steps", str(STEPS_PER_CHUNK)]
    if resume is not None:
        cmd += ["--resume", str(resume)]  # 续跑省略 --steps，自动算剩余步数
    run_stream(cmd, log_path=run_log, check=True)


def eval_probe(args, ckpt: Path, log_path: Path, adversarial: bool):
    cmd = [sys.executable, "-m", "evaluation.q_probe",
           "--checkpoint", str(ckpt), "--log", str(log_path)]
    if adversarial:
        cmd.append("--adversarial")
    _, text = run_stream(cmd, log_path=None, check=False)
    total, denom = parse_total(text)
    adv, adv_denom, invalid = parse_adversarial(text) if adversarial else (None, None, None)
    return {"total": total, "denom": denom, "adv": adv,
            "adv_denom": adv_denom, "invalid": invalid, "raw_tail": text[-1500:]}


def eval_loop(args, ckpt: Path, out_path: Path, adversarial: bool):
    cmd = [sys.executable, "-m", "evaluation.loop",
           "--checkpoint", str(ckpt), "--out", str(out_path)]
    if adversarial:
        cmd.append("--adversarial")
    _, text = run_stream(cmd, log_path=None, check=False)
    total, denom = parse_total(text)
    adv, adv_denom, invalid = parse_adversarial(text) if adversarial else (None, None, None)
    return {"total": total, "denom": denom, "adv": adv,
            "adv_denom": adv_denom, "invalid": invalid, "raw_tail": text[-1500:]}


def eval_causal(args, ckpt: Path, out_dir: Path):
    cmd = [sys.executable, "-m", "evaluation.causal_probe",
           "--checkpoint", str(ckpt), "--dir", str(out_dir)]
    _, text = run_stream(cmd, log_path=None, check=False)
    q0, arr = parse_causal(text)
    return {"q0": q0, "arrival": arr, "raw_tail": text[-1200:]}


def eval_diag_q3(args, ckpt: Path, out_path: Path, adversarial: bool):
    cmd = [sys.executable, "-m", "evaluation.diag_q3_steps",
           "--checkpoint", str(ckpt), "--out", str(out_path)]
    if adversarial:
        cmd.append("--adversarial")
    _, text = run_stream(cmd, log_path=None, check=False)
    adv, adv_denom, invalid = parse_adversarial(text) if adversarial else (None, None, None)
    return {"by_loc": parse_diag_q3(text), "adv": adv,
            "adv_denom": adv_denom, "invalid": invalid,
            "raw_tail": text[-1500:]}


def make_fixed_dataset(args, ckpt: Path, end_step: int, work: Path):
    """把最终 .pt 做成固定数据集（标题被占就自动加 -v2/-v3 重试）。

    成功返回 dataset id；失败返回 None（检查点已在 Output 里，
    只警告、不杀整节——沿用第 15 块本子的规矩）。
    """
    if shutil.which("kaggle") is None:
        print("WARN: 本机没有 kaggle CLI，跳过数据集创建"
              "（检查点仍在 checkpoints_out/）", flush=True)
        return None
    stage = work / f"ds_stage_s{end_step}"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    shutil.copy2(ckpt, stage / ckpt.name)
    rc, _ = run_stream(["kaggle", "datasets", "init", "-p", str(stage)],
                       log_path=None, check=False)
    if rc != 0:
        print(f"WARN: kaggle datasets init 失败（exit={rc}），跳过数据集创建",
              flush=True)
        return None
    meta_path = stage / "dataset-metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for attempt in range(3):
        suffix = "" if attempt == 0 else f" v{attempt + 1}"
        ds_id = f"zhanyingjia/gated-d1024-s{end_step}" + ("" if attempt == 0 else f"-v{attempt + 1}")
        meta["title"] = f"gated d1024 s{end_step} checkpoint{suffix}"
        meta["id"] = ds_id
        meta["licenses"] = [{"name": "CC0-1.0"}]
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"创建固定数据集：{ds_id}（第 {attempt + 1} 次尝试）", flush=True)
        rc, out = run_stream(["kaggle", "datasets", "create", "-p", str(stage)],
                             log_path=None, check=False)
        if rc != 0:
            print(f"WARN: datasets create exit={rc}，换标题再试", flush=True)
            continue
        rc2, files_out = run_stream(["kaggle", "datasets", "files", "-d", ds_id],
                                    log_path=None, check=False)
        if rc2 == 0 and ckpt.name in files_out:
            print(f"固定数据集已建成并核对：{ds_id}，含 {ckpt.name}", flush=True)
            shutil.rmtree(stage, ignore_errors=True)
            return ds_id
        print("WARN: 数据集建完但文件列表里没见到 .pt，换标题再试", flush=True)
    print(f"WARN: 固定数据集创建 3 次都失败，ds_stage 保留在 {stage}，"
          "检查点仍在 checkpoints_out/，下次可手动建", flush=True)
    (stage / "dataset_create_FAILED.txt").write_text(
        "dataset create failed 3 times; checkpoint is safe in checkpoints_out/",
        encoding="utf-8")
    return None


# --- 主流程 ---------------------------------------------------------------

def load_ledger(path: Path):
    entries = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
                entries[e["end_step"]] = e
            except (json.JSONDecodeError, KeyError):
                continue
    return entries


def append_ledger(path: Path, entry: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run_chunk(args, idx: int, start_ckpt: Path, start_step: int,
              ledger: dict, work: Path, repo: Path):
    end_step = start_step + STEPS_PER_CHUNK
    out_dir = work / "checkpoints_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = out_dir / f"generalist3_d1024_s{end_step}.pt"
    ckpt_name = f"generalist3_d1024_s{end_step}.pt"
    repo_ckpt = repo / "checkpoints" / ckpt_name
    repo_last = repo / "checkpoints" / f"generalist3_d1024_s{end_step}_last.pt"
    csv_path = work / f"train_s{end_step}.csv"
    run_log = work / f"train_s{end_step}.log"

    # 幂等：已跑完且最终 .pt 还在的块直接跳过。
    done = ledger.get(end_step)
    if done and done.get("status") == "done" and final_ckpt.exists():
        print(f"=== 第 {idx} 块 s{start_step}->s{end_step}：台账已有 done，"
              "跳过 ===", flush=True)
        return {"chunk": idx, "start_step": start_step, "end_step": end_step,
                "status": "skipped", "final_ckpt": str(final_ckpt)}

    # 磁盘门：不够直接报错停（第 15 块本子的规矩）。
    remaining = args.chunks - idx + 1
    need = max(MIN_FREE_GB, remaining * CKPT_GB + BUFFER_GB)
    have = free_gb(work)
    print(f"=== 第 {idx} 块 s{start_step}->s{end_step}：磁盘剩余 {have:.1f} GB，"
          f"需要 >= {need:.1f} GB ===", flush=True)
    if have < need:
        raise RuntimeError(f"磁盘剩余 {have:.1f} GB < 需要 {need:.1f} GB，"
                           "停止，不开训")

    entry = {"chunk": idx, "start_step": start_step, "end_step": end_step,
             "started_at": now_iso(), "status": "running"}

    # ---- 前半段：15,000 步，cosine 按 30,000 步走 ----
    print(f"=== 前半段：{start_step} + {args.gate_at} 步"
          f"（cosine 总 {STEPS_PER_CHUNK} 步） ===", flush=True)
    train_half(args, init=start_ckpt, steps=args.gate_at, out_ckpt=repo_ckpt,
               log_csv=csv_path, run_log=run_log)
    if not repo_last.exists():
        raise RuntimeError(f"前半段结束但没见到断点 {repo_last}，停止")

    # ---- 门：第 15,000 步 loss + 对抗分 ----
    rows = read_loss_csv(csv_path)
    opening, loss_gate, loss_ok = gate_loss_check(rows, args.gate_at,
                                                 args.gate_loss_tol)
    print(f"GATE loss：开局均值 {opening:.4f}（第 2–4 个记录点），"
          f"门控均值 {loss_gate:.4f}（最后 3 个记录点，容差 "
          f"+{args.gate_loss_tol:.2f}）", flush=True)
    gate_probe = eval_probe(args, repo_last, work / f"gate_qprobe_s{end_step}.log",
                            adversarial=True)
    adv_gate = gate_probe["adv"]
    print(f"GATE 对抗：q_probe 对抗有效分 "
          f"{adv_gate}/{gate_probe['adv_denom']}（无效 "
          f"{gate_probe['invalid']} 题）", flush=True)
    prev_done = [e for e in ledger.values()
                 if e.get("status") == "done" and e.get("eval", {}).get("probe", {}).get("adv") is not None]
    prev_adv = prev_done[-1]["eval"]["probe"]["adv"] if prev_done else None
    entry["gate"] = {"opening_loss": round(opening, 4),
                     "loss_at_gate": round(loss_gate, 4),
                     "gate_loss_tol": args.gate_loss_tol,
                     "adv": adv_gate, "adv_denom": gate_probe["adv_denom"],
                     "invalid": gate_probe["invalid"],
                     "gate_adv_tol": args.gate_adv_tol,
                     "prev_adv": prev_adv}

    fail_reasons = []
    if not loss_ok:
        fail_reasons.append(
            f"门控 loss 均值 {loss_gate:.4f} 高于开局均值 {opening:.4f} + "
            f"容差 {args.gate_loss_tol:.2f}")
    if adv_gate is None:
        fail_reasons.append("对抗评测没跑出分数（检查点加载或评测失败）")
    elif adv_gate < args.gate_adv_min:
        fail_reasons.append(
            f"对抗有效分 {adv_gate} < 底线 {args.gate_adv_min}（模板替身是 0 分）")
    regress_reason = adv_regress_fail(adv_gate, prev_adv, args.gate_adv_tol,
                                      enabled=args.adv_regress)
    if regress_reason:
        fail_reasons.append(regress_reason)
    if fail_reasons:
        entry["status"] = "gate_fail"
        entry["gate_fail_reasons"] = fail_reasons
        entry["finished_at"] = now_iso()
        append_ledger(work / "chunk_ledger.jsonl", entry)
        print("GATE FAIL：" + "；".join(fail_reasons), flush=True)
        print(f"第 {idx} 块在第 {args.gate_at} 步止损：后半段不跑，"
              "数据集不建，额度省下来了。", flush=True)
        sys.exit(GATE_FAIL_EXIT)
    print(f"GATE PASS：门控 loss 均值 {loss_gate:.4f} <= 开局均值 "
          f"{opening:.4f} + 容差 {args.gate_loss_tol:.2f}，"
          f"对抗 {adv_gate} 分，继续后半段。", flush=True)

    # ---- 后半段：--resume 续跑剩余步数 ----
    print(f"=== 后半段：--resume 续跑剩余 "
          f"{STEPS_PER_CHUNK - args.gate_at} 步 ===", flush=True)
    train_half(args, resume=repo_last, steps=None, out_ckpt=repo_ckpt,
               log_csv=csv_path, run_log=run_log)
    if not repo_ckpt.exists():
        raise RuntimeError(f"后半段结束但没见到最终检查点 {repo_ckpt}，停止")

    # ---- 块末评测（全套，对抗开关全开）----
    print(f"=== 块末评测 s{end_step} ===", flush=True)
    probe = eval_probe(args, repo_ckpt, work / f"DIAG_Q0_S{end_step}.log",
                       adversarial=True)
    loop = eval_loop(args, repo_ckpt, work / f"loop_s{end_step}.jsonl",
                     adversarial=True)
    causal = eval_causal(args, repo_ckpt, work / f"run_causal_s{end_step}")
    diag = eval_diag_q3(args, repo_ckpt, work / f"diag_q3_s{end_step}.jsonl",
                        adversarial=True)
    entry["eval"] = {"probe": probe, "loop": loop,
                     "causal": causal, "diag_q3": diag}
    if probe["total"] is None and loop["total"] is None:
        # 两个评测都读不出分数：检查点很可能已损坏，不要拿它做数据集。
        raise RuntimeError(
            "块末评测读不出分数（探针与环都无 TOTAL 行），检查点可能已损坏，"
            "停止，不做数据集")
    print(f"块末：探针 {probe['total']}/{probe['denom']}（对抗 "
          f"{probe['adv']}/{probe['adv_denom']}，无效 {probe['invalid']}），"
          f"环 {loop['total']}/{loop['denom']}（对抗 {loop['adv']}/"
          f"{loop['adv_denom']}，无效 {loop['invalid']}），因果 "
          f"{causal['q0'][0]}/{causal['q0'][1]}，到达 "
          f"{causal['arrival'][0]}/{causal['arrival'][1]}", flush=True)
    if loop["total"] == 12:
        print("换货线：环 12/12 打平 s5100——换不换产品仍由用户定，"
              "这里只记录。", flush=True)

    # ---- 落盘：拷到 checkpoints_out + sha256 核对 + 固定数据集 ----
    shutil.copy2(repo_ckpt, final_ckpt)
    digest = sha256_file(final_ckpt)
    if digest != sha256_file(repo_ckpt):
        raise RuntimeError("拷到 checkpoints_out 后的 sha256 对不上，停止")
    print(f"最终检查点：{final_ckpt} sha256={digest}", flush=True)
    ds_id = make_fixed_dataset(args, final_ckpt, end_step, work)
    repo_ckpt.unlink(missing_ok=True)
    repo_last.unlink(missing_ok=True)
    entry["status"] = "done"
    entry["final_ckpt"] = str(final_ckpt)
    entry["sha256"] = digest
    entry["dataset"] = ds_id
    entry["finished_at"] = now_iso()
    append_ledger(work / "chunk_ledger.jsonl", entry)
    print(f"=== 第 {idx} 块完成：s{start_step}->s{end_step}，"
          f"数据集 {ds_id or '（未建成，检查点已在 Output 里）'} ===",
          flush=True)
    return entry


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="多块连跑自动化驱动（第 16 块验证 + 后续 3~5 块连跑）")
    ap.add_argument("--start", required=True,
                    help="底座检查点本地路径（笔记本第 5 格已 sha256 核对过）")
    ap.add_argument("--start-step", type=int, required=True,
                    help="底座的全局步数，如 4200")
    ap.add_argument("--chunks", type=int, default=1,
                    help="本节跑几块（验证先用 1，通过后改 5）")
    ap.add_argument("--gate-at", type=int, default=15000,
                    help="第几步设门（默认 15000，每块一半）")
    ap.add_argument("--config", default="configs/train_default.yaml")
    ap.add_argument("--work", default=".",
                    help="工作根目录（Kaggle 上是 /kaggle/working；"
                         "台账/日志/检查点输出都写这里）")
    ap.add_argument("--gate-loss-tol", type=float, default=0.5,
                    help="loss 门的容差（默认 0.5：门控均值高于开局均值 + 0.5 才停）")
    ap.add_argument("--gate-adv-min", type=int, default=1,
                    help="对抗门底线（默认 1：至少赢过得 0 分的模板替身）")
    ap.add_argument("--no-adv-regress", dest="adv_regress", action="store_false",
                    default=True,
                    help="关闭“对抗分不得低于上一块”这条（默认开启）")
    ap.add_argument("--gate-adv-tol", type=int, default=1,
                    help="不退步门容差（默认 1：半程对抗分低于上一块块末"
                         "超过此数才停；半程对块末口径差 + 抖动，"
                         "第 19 块半程 15 对块末 16 被拦后定的）")
    args = ap.parse_args(argv)

    repo = Path.cwd()
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    start_ckpt = Path(args.start)
    if not start_ckpt.exists():
        raise SystemExit(f"底座检查点不存在：{start_ckpt}")
    ledger_path = work / "chunk_ledger.jsonl"
    ledger = load_ledger(ledger_path)
    print(f"多块连跑：{args.chunks} 块，每块 {STEPS_PER_CHUNK} 步，"
          f"门在第 {args.gate_at} 步；底座 {start_ckpt} "
          f"(s{args.start_step})；工作目录 {work}", flush=True)

    prev = start_ckpt
    cur_step = args.start_step
    results = []
    for idx in range(1, args.chunks + 1):
        entry = run_chunk(args, idx, prev, cur_step, ledger, work, repo)
        results.append(entry)
        ledger[entry["end_step"]] = entry
        if entry["status"] == "done":
            prev = Path(entry["final_ckpt"])
            cur_step = entry["end_step"]
        elif entry["status"] == "skipped":
            prev = Path(entry["final_ckpt"])
            cur_step = entry["end_step"]
        else:  # gate_fail 时 run_chunk 里已 exit，不会到这里
            break

    summary = work / "RUN_SUMMARY.md"
    lines = [f"# 多块连跑结果（{now_iso()}）", "",
             f"底座：{start_ckpt} (s{args.start_step})，"
             f"本节 {args.chunks} 块，门第 {args.gate_at} 步", ""]
    for e in results:
        ev = e.get("eval", {})
        probe = ev.get("probe", {})
        loop = ev.get("loop", {})
        lines.append(
            f"- s{e['start_step']}->s{e['end_step']}：{e['status']}；"
            f"探针 {probe.get('total')}/{probe.get('denom')}（对抗 "
            f"{probe.get('adv')}/{probe.get('adv_denom')}）；环 "
            f"{loop.get('total')}/{loop.get('denom')}（对抗 "
            f"{loop.get('adv')}/{loop.get('adv_denom')}）；"
            f"数据集 {e.get('dataset') or '未建成'}；"
            f"sha256 {str(e.get('sha256', ''))[:16]}…")
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"台账：{ledger_path}；汇总：{summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
