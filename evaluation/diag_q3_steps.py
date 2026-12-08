#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Q3 昼夜诊断：对一个检查点，在多个时间步（白天与夜晚）逐个问 Q3，
看模型到底在哪些步答对、哪些步答错，判别 Q3 失败的形态。

背景（第 8 块诊断）：探针 Q3 只在取经路第 2 步（白天）问一题，
环内 Q3 只在第 0 步（白天）问三次——所有 Q3 测量都在白天状态上。
模型在白天全答“夜晚”，但没人测过它在夜晚状态下答什么：
若夜晚也答夜晚，是全局“夜晚”先验；若夜晚答对、白天答错，
是昼夜映射本身反了；若各步表现不一，看步数有没有规律。

用法：
  python -m evaluation.diag_q3_steps --checkpoint checkpoints/generalist3_d1024_s2400.pt
  python -m evaluation.diag_q3_steps --checkpoint <ckpt.pt> --out diag_q3_s2400.jsonl
每步用全新的 Sidecar（记忆缓存为空），只测权重本身，不测记忆。
输出：每步打印 + 可选 jsonl（step/location/daynight/reply/ok）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation._common import load_model_and_tokenizer  # noqa: E402
from evaluation.adversarial import make_variant, score_pair  # noqa: E402
from evaluation.scoring import score  # noqa: E402
from evaluation.sidecar import Sidecar  # noqa: E402
from evaluation.world_state import WorldState  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Q3 昼夜诊断：逐步问 Q3（白天/夜晚）")
    ap.add_argument("--checkpoint", required=True, help="已转换的 .pt 检查点路径")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--locs", default="取经路,高老庄",
                    help="逗号分隔的地点（默认 取经路,高老庄）")
    ap.add_argument("--steps", default="0-15",
                    help="步数范围，如 0-15（默认 0-15，覆盖两个完整昼夜周期）")
    ap.add_argument("--out", default=None, help="写出 jsonl 的路径（可选）")
    ap.add_argument("--adversarial", action="store_true",
                    help="对抗计分：原题答对后追加昼夜翻转的变体一问；"
                    "原题对 + 变体错 = 该题无效（0 分）。传统分口径不变，"
                    "另行输出对抗分与无效数")
    args = ap.parse_args()

    lo, hi = (int(x) for x in args.steps.split("-"))
    locs = [x for x in args.locs.split(",") if x]

    try:
        model, tok, step, config, extra = load_model_and_tokenizer(
            args.checkpoint, args.device)
    except Exception as e:
        print(f"ERROR: 无法加载检查点：{e}", file=sys.stderr)
        sys.exit(2)
    print(f"model loaded: {args.checkpoint} step={step} "
          f"merge={config.get('merge_method')} d={config.get('d_model')}",
          flush=True)

    out_f = open(args.out, "w", encoding="utf-8") if args.out else None
    rows = []
    adv_pairs = []  # 对抗成对结果（只在 --adversarial 时记）
    for loc in locs:
        for t in range(lo, hi + 1):
            st = WorldState(loc)
            st.time_step = t
            # 全新 Sidecar：记忆缓存为空，只测权重本身。
            sc = Sidecar(model, tok, state=st, max_new=24, device=args.device)
            reply, err, note = sc.ask_question(3)
            true_dn = st.day_night()
            ok = err == 0.0
            row = {"step": t, "location": loc, "daynight": true_dn,
                   "reply": reply, "ok": ok, "note": note}
            if args.adversarial and ok:
                # 变体只在原题答对时跑；全新 Sidecar 记忆为空，变体那一问
                # 不写记忆（ask_question 的 variant_state 路径保证）。
                var_state, var_desc = make_variant(st, 3)
                vreply, verr, vnote = sc.ask_question(
                    3, variant_state=var_state)
                pair = score_pair(True, verr == 0.0)
                adv_pairs.append({"location": loc, "step": t,
                                  "orig_ok": True, "var_ok": verr == 0.0,
                                  "adv_ok": pair["adv_ok"],
                                  "invalid": pair["invalid"],
                                  "variant": var_desc, "var_reply": vreply})
                row["adv"] = {"variant": var_desc, "var_reply": vreply,
                              "var_ok": verr == 0.0, "var_note": vnote,
                              "adv_ok": pair["adv_ok"],
                              "invalid": pair["invalid"]}
                print(f"loc={loc} step={t:2d} {true_dn} ADV {var_desc} "
                      f"{'PASS' if verr == 0.0 else 'FAIL-invalid'} "
                      f"{vnote} reply={vreply[:40]!r}", flush=True)
            rows.append(row)
            if out_f:
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                out_f.flush()
            print(f"loc={loc} step={t:2d} {true_dn} "
                  f"{'PASS' if ok else 'FAIL'} {note} reply={reply[:40]!r}",
                  flush=True)
    if out_f:
        out_f.close()

    for loc in locs:
        sub = [r for r in rows if r["location"] == loc]
        day = [r for r in sub if r["daynight"] == "白天"]
        night = [r for r in sub if r["daynight"] == "夜晚"]
        print(f"{loc}: 白天 {sum(1 for r in day if r['ok'])}/{len(day)}，"
              f"夜晚 {sum(1 for r in night if r['ok'])}/{len(night)}，"
              f"总计 {sum(1 for r in sub if r['ok'])}/{len(sub)}", flush=True)
    if args.adversarial:
        # 对抗分：分母是全部行数（原题错的行变体不跑，计 0 分）。
        adv_total = sum(1 for p in adv_pairs if p["adv_ok"])
        invalid = sum(1 for p in adv_pairs if p["invalid"])
        print(f"ADVERSARIAL: {adv_total}/{len(rows)} "
              f"(传统 {sum(1 for r in rows if r['ok'])}/{len(rows)}，"
              f"无效 {invalid} 行)", flush=True)
        for loc in locs:
            sub = [r for r in rows if r["location"] == loc]
            adv_loc = sum(1 for p in adv_pairs
                          if p["location"] == loc and p["adv_ok"])
            print(f"  {loc} adv: {adv_loc}/{len(sub)}", flush=True)
    if args.out:
        print(f"rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
