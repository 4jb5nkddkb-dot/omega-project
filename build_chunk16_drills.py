#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第 16 块教学记录（chunk 16 用，s4200/s4500 -> s4800）。

依据：s4500 诊断（docs/CHUNK15_DIAGNOSIS_S4500.md）+ 稀释修法简报
（briefs/CHUNK16_DILUTION_FIX_DESIGN.md §3）。只补一组 Q3 昼夜
最小对比对（7 组，照第 10 块先例的量）。

关键核对（2026-12-10，实现时发现）：Q3 边界最小对并非全缺——
probe_format_records.jsonl 与第 12 块 A3 里已有大量 step 3 白天 /
step 4 夜晚的裸 Q3 对（随身 [] 全 7 地齐全；随身 ["金箍棒"] 的
3/4 格子缺 12 格）。直接按“7 地 × step 3/4 裸随身 []”写会造出
与第 12 块 A3 逐字相同的重复记录。故本文件只补缺的格子：

- 同一地点 × 第 3 步白天 / 第 4 步夜晚（昼夜边界，step 3/4 是白天/
  夜晚的翻转点；第 12 块诊断：模型没见过跨边界的最小对，学到的
  可能是点映射而不是“步数 -> 昼夜”的规则）。
- 全组随身固定 ["金箍棒"]：补齐后 7 地各有一组完整的 (3 白天, 4 夜晚)
  最小对；缺格 12 条（花果山缺夜晚 1、水帘洞缺白天 1、其余 5 地
  各缺 2）。
- 裸格式（memory_prefix ""）：诊断已定记忆前缀是“有害放大器”，
  新记录不带前缀；答案区只差昼夜词（现在是白天。/ 现在是夜晚。），
  其余逐字相同，答案区 loss 强迫模型读昼夜字段。
- 可见物品与随身一致：金箍棒在身上时，花果山可见只剩蟠桃（与第 10
  块花果山 Q3 记录同式）；其余地点可见物品按
  evaluation/world_state.py 的 canonical 摘要。

采样修法（钻取流、答案锚定窗口、答案区 loss）见 training/dataset.py
的 drill_stream / make_batch_fn(drill=...)；本文件只负责记录本身。
12 条记录写入 data/processed/chunk16_drills.jsonl。
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "processed" / "chunk16_drills.jsonl"

QUESTION = "现在是白天还是夜晚。"
CHARS = "孙悟空、唐僧、猪八戒、沙僧、白龙马"
# 地点 -> （可见物品，在场人物）：金箍棒在身上，不再列入可见。
LOCATIONS = [
    ("花果山", "蟠桃", CHARS),
    ("水帘洞", "无", CHARS),
    ("高老庄", "九齿钉耙", CHARS),
    ("流沙河", "月牙铲", CHARS),
    ("取经路", "锦襕袈裟", CHARS),
    ("南海", "紫金钵盂", CHARS + "、观音"),
    ("天宫", "无", CHARS),
]
# 补缺的格子：地点 -> 缺的步数（3 白天 / 4 夜晚）。
# 核对：probe_format_records.jsonl 已有其余 (地点, 随身金箍棒, 步数) 格。
MISSING = {
    "花果山": [4],
    "水帘洞": [3],
    "高老庄": [3, 4],
    "流沙河": [3, 4],
    "取经路": [3, 4],
    "南海": [3, 4],
    "天宫": [3, 4],
}
STEP_WORD = {3: "第三步", 4: "第四步"}
DAY_WORD = {3: "白天", 4: "夜晚"}
ANSWER = {3: "现在是白天。", 4: "现在是夜晚。"}


def _record(loc, visible, chars, step):
    summary = (f"世界状态。在场人物{chars}。可见物品{visible}。"
               f"随身物品金箍棒。时间{STEP_WORD[step]}"
               f"{DAY_WORD[step]}。你在{loc}。")
    text = f"{summary}\n{QUESTION}{ANSWER[step]}"
    return {
        "text": text,
        "summary": summary,
        "answer_start": len(summary) + 1 + len(QUESTION),
        "state": {"loc": loc, "time_step": step,
                  "carried": ["金箍棒"]},
        "question": QUESTION,
        "answer": ANSWER[step],
        "memory_prefix": "",
    }


def build():
    by_loc = {loc: (vis, ch) for loc, vis, ch in LOCATIONS}
    recs = []
    for loc, steps in MISSING.items():
        vis, ch = by_loc[loc]
        for step in steps:
            recs.append(_record(loc, vis, ch, step))
    return recs


def _corpus_texts():
    """已有全部 .jsonl 记录的 text 集合（不含本文件）。"""
    proc = ROOT / "data" / "processed"
    seen = set()
    for name in proc.glob("*.jsonl"):
        if name.name == "chunk16_drills.jsonl":
            continue
        for line in name.read_text(encoding="utf-8").splitlines():
            if line.strip():
                seen.add(json.loads(line)["text"])
    return seen


def verify(recs):
    assert len(recs) == 12, f"应为 12 条（补缺格），实得 {len(recs)}"
    seen = _corpus_texts()
    for r in recs:
        assert r["text"][r["answer_start"]:] == r["answer"], \
            f"answer_start 错位：{r['text'][:60]!r}"
        assert r["answer"].count("。") == 1, "答案应为单句"
        assert r["memory_prefix"] == "", "第 16 块 Q3 对应为裸格式"
        assert r["text"] not in seen, f"与已有记录重复：{r['text'][:60]!r}"
    # 最小对：补完后 7 地各有一组完整的 (3 白天, 4 夜晚) 对——
    # 新补的格 + 库里已有的配对格，除时间词与答案昼夜词外逐字相同。
    for loc, steps in MISSING.items():
        for step in steps:
            other = 3 if step == 4 else 4
            partner = None
            for r in recs:
                if r["state"]["loc"] == loc \
                        and r["state"]["time_step"] == other:
                    partner = r
            if partner is None:
                vis = dict((l, v) for l, v, _ in LOCATIONS)[loc]
                ch = dict((l, c) for l, _, c in LOCATIONS)[loc]
                partner = _record(loc, vis, ch, other)
                assert partner["text"] in seen, \
                    f"配对格应在库里已有：{loc} step {other}"
            mine = [r for r in recs if r["state"]["loc"] == loc
                    and r["state"]["time_step"] == step][0]
            assert mine["summary"].replace(
                "第三步白天", "X").replace("第四步夜晚", "X") == \
                partner["summary"].replace(
                    "第三步白天", "X").replace("第四步夜晚", "X"), loc
            assert mine["state"]["carried"] == \
                partner["state"]["carried"] == ["金箍棒"]


if __name__ == "__main__":
    recs = build()
    verify(recs)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                           for r in recs), encoding="utf-8")
    print(f"wrote {OUT} ({len(recs)} records)")
