#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第 15 块 H1 记录包（chunk15_h1_drills.jsonl）。

诊断结论（docs/CHUNK15_DIAGNOSIS.md §2b，2026-12-07）：
- H1 定罪：环 Q2 三步首句全错（step 3/7“随身物品蟠桃。”、step 11
  “随身物品锦襕袈裟。”），Q0 环 step 9 首句也错（“你在花果山。”）。
  第 14 块的 16 条只修了裸格式探针，缓存语境下的首句没修住。
- H3 不成立：三步 Q2 生效的记忆行里一个物品名都没有。
- 第 14 块 B 组前缀是干净的标准答案行，运行时前缀是模型原话
  （带复读/续写碎片）。本包用 loop_s4200.jsonl 里真实的缓存行，
  由 evaluation/sidecar.py 的 CognitiveMemoryBuffer 原样重放得到，
  不手写、不美化。

包结构（共 38 条）：
- A. Q2 核心（21 条）：3 个真实环前缀（step 3/7/11）× 7 种随身态
  （空 + 6 件物品各带一件）。同前缀、不同随身槽，答案只跟随身槽走，
  逼模型读随身槽而不是抄可见槽/凭空捏。答案单句。
- B. Q0 搭车（17 条）：探针格式 7 地点（step 2）+ 寄存器格式 7 地点
  （step 2）+ 环格式 3 个真实前缀（step 1/5/9，S0）。答案 = 回答句
  + 一次安全复述（只复述本状态真地点），治探针/登记的续写污染。
  注意：B 组探针/登记记录与既有单句记录是“扩展”关系（新答案以前
  句为前缀），不是 chunk 12 式的冲突（同提示、不同答案）。脚本会
  把扩展逐条打印出来；真冲突（同提示、答案在共享部分不一致）则
  报错退出，不写文件。

用法：
  python3 build_chunk15_h1.py
输出：data/processed/chunk15_h1_drills.jsonl
校验：answer_start 断言、词表外字符检查、与全部 processed/*.jsonl
  的冲突/扩展/重复检查。任一真冲突即退出，不写文件。
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# sidecar.py 在顶层 import inference.generate（torch），但本脚本只用
# 其中纯标准库的 CognitiveMemoryBuffer，从不调 generate。先把
# inference.generate 打桩，避免拉 torch；若将来有人调 generate，
# 桩会直接报错，不会静默跑偏。
import types as _types

_inference = _types.ModuleType("inference")
_inference.__path__ = []
_gen = _types.ModuleType("inference.generate")


def _stub_generate(*a, **k):
    raise RuntimeError("inference.generate is stubbed in build_chunk15_h1.py")


_gen.generate = _stub_generate
_inference.generate = _gen
sys.modules.setdefault("inference", _inference)
sys.modules.setdefault("inference.generate", _gen)

from evaluation.sidecar import CognitiveMemoryBuffer  # noqa: E402
from evaluation.scoring import LOCATIONS_LIST, QUESTIONS  # noqa: E402
from evaluation.world_state import ITEMS, WorldState, world_prompt  # noqa: E402

LOOP_PATH = PROJECT_ROOT / "data" / "processed" / "chunk15_h1_drills.jsonl"
LOOP_SRC = Path("/home/hatch/workspace/browser_downloads/node-session-90198f96-9aee-455d-a8d5-0e17139e5015/browser-download-20261208T030700.925223478Z-0-loop_s4200.jsonl")
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunk15_h1_drills.jsonl"
VOCAB_PATH = PROJECT_ROOT / "data" / "processed" / "generalist_vocab.json"

Q0, Q1, Q2, Q3 = QUESTIONS
ITEM_HOME = dict(ITEMS)  # 物品名 -> 初始地点


def s0_summary() -> str:
    return WorldState().summary()


def carried_summary(item):
    """随身带一件物品、人在取经路、时间第零步的真实状态摘要。

    用工具真实走出来（去物品所在地拾取，再回取经路），再把时间步
    拨回 0，使摘要除可见/随身两槽外与 S0 完全一致，对比最干净。
    """
    st = WorldState()
    if item is not None:
        home = ITEM_HOME[item]
        if home != st.visitor_location:
            st.tools()["移动"](home)
        res = st.tools()["拾取"](item)
        assert "拾起了" in res, f"take failed: {item} -> {res}"
        if st.visitor_location != "取经路":
            st.tools()["移动"]("取经路")
    st.time_step = 0
    assert st.carried_items() == ([item] if item else []), st.carried_items()
    assert st.visitor_location == "取经路"
    return st.summary(), {"loc": "取经路", "time_step": 0,
                          "carried": [item] if item else []}


def make_state(loc, step=2):
    """q_probe.py 同款：用工具真实走出来的状态（保证可达）。"""
    st = WorldState()
    if loc != st.visitor_location:
        st.tools()["移动"](loc)
    st.time_step = step
    return st


def replay_prefixes():
    """用真实 CognitiveMemoryBuffer 重放 loop_s4200 的 12 步。

    返回 {step_no: prefix}，prefix 是该步提问前 format_examples()
    的返回值（行 + 末尾换行，无行则为空串）。只存答对的步，与线上
    完全一致。
    """
    rows = [json.loads(l) for l in open(LOOP_SRC, encoding="utf-8")]
    assert len(rows) == 12, len(rows)
    buf = CognitiveMemoryBuffer(capacity=3)
    s0 = s0_summary()
    prefixes = {}
    for r in rows:
        prefixes[r["step"]] = buf.format_examples(state=s0)
        if r["grounded_error"] == 0.0:
            buf.add_success(s0, r["question_text"], r["reply"])
    return prefixes, rows


def emit(text, summary, question, answer, state, memory_prefix, fmt, source):
    answer_start = len(text) - len(answer)
    assert text[answer_start:] == answer, (text, answer)
    assert text[:answer_start].endswith(question), text
    return {"text": text, "summary": summary, "answer_start": answer_start,
            "state": state, "question": question, "answer": answer,
            "memory_prefix": memory_prefix, "format": fmt, "source": source}


def build():
    prefixes, rows = replay_prefixes()
    s0 = s0_summary()
    records = []

    # ---- A. Q2 核心：3 个真实环前缀 × 7 种随身态 -------------------------
    carried_options = [None] + list(ITEMS.keys())
    for step_no in (3, 7, 11):
        prefix = prefixes[step_no]
        for item in carried_options:
            summary, state = carried_summary(item)
            carried = state["carried"]
            answer = "随身物品" + ("、".join(carried) if carried else "无") + "。"
            prompt = prefix + summary + "\n" + Q2
            text = prompt + answer
            records.append(emit(text, summary, Q2, answer, state, prefix,
                                "loop", f"loop_s4200 step {step_no}"))

    # ---- B. Q0 搭车：探针 + 寄存器（7 地点，step 2）+ 环（3 前缀，S0）--
    for loc in LOCATIONS_LIST:
        st = make_state(loc, step=2)
        summary = st.summary()
        state = {"loc": loc, "time_step": 2, "carried": []}
        answer = f"你在{loc}。你在{loc}。"
        # 探针格式：摘要 + 问题
        text = summary + "\n" + Q0 + answer
        records.append(emit(text, summary, Q0, answer, state, "",
                            "probe", "q0-safe-continuation"))
        # 寄存器格式：地点句 + 摘要 + 问题
        reg = summary[summary.rfind("你在"):]
        text = reg + "\n" + summary + "\n" + Q0 + answer
        records.append(emit(text, summary, Q0, answer, state, "",
                            "register", "q0-safe-continuation"))
    for step_no in (1, 5, 9):
        prefix = prefixes[step_no]
        answer = "你在取经路。你在取经路。"
        text = prefix + s0 + "\n" + Q0 + answer
        records.append(emit(text, s0, Q0, answer,
                            {"loc": "取经路", "time_step": 0, "carried": []},
                            prefix, "loop", f"loop_s4200 step {step_no}"))
    return records, prefixes


def validate(records):
    # 1. 词表外字符（\n 除外，沿用既有记录的写法）
    vocab = set(json.load(open(VOCAB_PATH, encoding="utf-8"))["chars"])
    bad = {}
    for i, r in enumerate(records):
        oov = sorted({c for c in r["text"] if c != "\n" and c not in vocab})
        if oov:
            bad[i] = oov
    assert not bad, f"OOV chars: {bad}"

    # 2. 与全部 processed/*.jsonl 的冲突/扩展/重复检查
    proc = PROJECT_ROOT / "data" / "processed"
    existing = {}  # prompt -> set(answers)
    full = {}  # full text -> answer
    for f in sorted(proc.glob("*.jsonl")):
        if f.name == OUT_PATH.name:
            continue
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            t, a = rec["text"], rec.get("answer", "")
            start = rec.get("answer_start")
            prompt = t[:start] if isinstance(start, int) else t
            existing.setdefault(prompt, set()).add(a)
            full[t] = a
    n_dup = n_ext = 0
    kept = []
    for r in records:
        prompt = r["text"][:r["answer_start"]]
        if r["text"] in full:
            if full[r["text"]] == r["answer"]:
                n_dup += 1
                print(f"  DUPLICATE(skip): {r['text'][:60]!r}")
                continue
            raise SystemExit(f"CONFLICT full-text same, answer differs: "
                             f"{r['text'][:80]!r}")
        if prompt in existing:
            olds = existing[prompt]
            if all(r["answer"].startswith(o) for o in olds if o):
                n_ext += 1
                print(f"  EXTENSION(ok, answer extends old): "
                      f"prompt={prompt[-40:]!r} old={sorted(olds)!r} "
                      f"new={r['answer']!r}")
            else:
                raise SystemExit(
                    f"CONFLICT same prompt, different answer:\n"
                    f"  prompt={prompt!r}\n  old={sorted(olds)!r}\n"
                    f"  new={r['answer']!r}")
        kept.append(r)
    # 3. 包内自查：同提示不同答案
    seen = {}
    for r in kept:
        prompt = r["text"][:r["answer_start"]]
        if prompt in seen and seen[prompt] != r["answer"]:
            raise SystemExit(f"CONFLICT within pack: {prompt!r}")
        seen[prompt] = r["answer"]
    print(f"validation: {len(records)} built, {len(kept)} kept, "
          f"{n_dup} duplicates skipped, {n_ext} extensions noted, "
          f"0 conflicts")
    return kept


def main():
    records, prefixes = build()
    for step_no in (3, 7, 11, 1, 5, 9):
        print(f"--- prefix step {step_no} ({len(prefixes[step_no])} chars) ---")
        print(prefixes[step_no], end="")
        print("--- end ---")
    records = validate(records)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"wrote {len(records)} records -> {OUT_PATH}")
    print("  by format:", dict(Counter(r["format"] for r in records)))
    print("  by question:", dict(Counter(r["question"] for r in records)))
    print("  Q2 carried states:",
          dict(Counter(tuple(r["state"]["carried"])
                       for r in records if r["question"] == Q2)))


if __name__ == "__main__":
    main()
