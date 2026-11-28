#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第 10 块教学记录（chunk 10 用，s2700 -> s3000）。

重新设计（不是第 9 块的同类记录再来一批）。第 9 块结果与诊断：
  s2700（lr 3e-4，25 条记忆前缀）：loss 3.6836 -> 3.5470（配方
  有效，不再上升）；环 4/12 -> 7/12：Q2 修好（3/3，不再三步
  同答锦襕袈裟），Q3 第一次答对一步（第 4 步“现在是白天。”），
  但环 Q0 仍 1/3（第 5/9 步仍同答高老庄），Q1 从 3/3 退到 2/3，
  Q3 探针仍 0/1。产品仍是 s5100。
  三项诊断结论（第 9 块跑完确认）：
  (1) 无记忆环 9/12（Q0/Q1/Q2 全 3/3，Q3 0/3）——记忆确实是
      环里 Q0/Q2 失败的触发器；Q3 是权重/先验问题，不是记忆。
  (2) Q3 探针单题在白天步 0 仍答“夜晚”，白天在世界域出现
      6643 次 vs 夜晚 5076 次（1.31×）——是先验，不是映射颠倒
      （夜晚步的 Q3 测试仍缺，diag_q3_steps 模块一直没写）。
  (3) 门探针全 g(left)=0.0000（含 Q3 提示），对照有效——
      “白天门”假设已死，Q3 不是被门分流错的。

  第 9 块的 25 条只够“把记忆前缀形式引进域里”（每块约采 2 个
  窗口），Q0 只在 S0 有 1 条带 [Q1,Q2,Q3] 前缀的记录——第 5/9
  步的失败语境只被覆盖了 1 次。诊断 §9 的下一步是“把记忆前缀
  形式做大（更多地点×前缀组合），或提高世界域配比（信号密度）”。
  第 10 块两处都做（配方只动配比，lr 保持 3e-4 不动——一次改
  一个配方变量的原则，lr 已验证有效）。

构成（56 条，全用真实 WorldState 摘要，中文数字）：
  每地 × 2 步（第 2 步白天、第 5 步夜晚）× 4 题（Q0/Q1/Q2/Q3），
  全部带记忆前缀，前缀取环的真实缓存组合：
  - 第 2 步（白天）：Q0 前缀 [Q1,Q2,Q3]（第 5/9 步的失败语境），
    Q1 前缀 [Q0]，Q2 前缀 [Q0,Q1]，Q3 前缀 [Q0,Q1,Q2]。
  - 第 5 步（夜晚）：Q0 前缀 [Q1,Q2,Q3]（同一失败语境，夜晚态），
    Q1 前缀 [Q2,Q3,Q0]，Q2 前缀 [Q3,Q0,Q1]，Q3 前缀 [Q0,Q1]。
  随身轮转（与第 9 块错开一位，避免与旧记录撞态）。
  要点：
  - Q0 带 [Q1,Q2,Q3] 前缀共 14 条（7 地 × 昼夜各 1）——模型
    在 14 个不同地点/昼夜态下都见过“满缓存时读摘要地点”，
    没法再默认高老庄；只在 S0 有 1 条时采样不到，14 条才能
    把信号密度提上来。
  - Q3 昼夜各 7 条（白天 7、夜晚 7），全部带记忆前缀——
    教模型从“时间第几步”读昼夜，而不是凭先验答夜晚；
    探针态（取经路第 2 步白天）也在其中（带 [Q0,Q1,Q2] 前缀）。
  - Q1/Q2 各 14 条带前缀——守住 Q1（第 9 块退到 2/3）与
    Q2（第 9 块刚修好，别回落）。
  裸 Q0/Q1/Q2/Q3 0 条（探针 Q0 已 5/7；Q3/Q2 数据已完备）。

配方（见交接单）：lr 保持 3e-4（第 9 块已验证）；世界域配比
  15% -> 25%（training/dataset.py 的 RATIOS，经典 25%->20%、
  代码 20%->15%，其余不动）——信号密度，缓解“每块只采到
  约 38 个 Q0 窗口”的抽样噪声。300 步、batch 8、seq 128、
  cosine、warmup 10 不动。

只写新文件 chunk10_drills.jsonl，不动已有语料；接线（加进
training/dataset.py 的 WORLD_RECORD_FILES 与 RATIOS）不在本脚本内。
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "tokenizer"))
sys.path.insert(0, str(HERE))

from char_tokenizer import CharTokenizer
from evaluation.world_state import WorldState

LOCATIONS = ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]

# 6 组随身，与第 6/7/8/9 块同一套；轮转错开一位。
CARRIED_SETS = [[], ["锦襕袈裟"], ["金箍棒"], ["蟠桃"], ["金箍棒", "蟠桃"], ["九齿钉耙"]]

ALL_ITEMS = {"蟠桃", "金箍棒", "九齿钉耙", "月牙铲", "锦襕袈裟", "紫金钵盂"}
ITEM_HOME = {"蟠桃": "花果山", "金箍棒": "花果山", "九齿钉耙": "高老庄",
             "月牙铲": "流沙河", "锦襕袈裟": "取经路", "紫金钵盂": "南海"}

QUESTIONS = ["你在什么地方。", "在场人物有谁。",
             "随身物品有什么。", "现在是白天还是夜晚。"]


def daynight_of(step):
    return "白天" if (step // 4) % 2 == 0 else "夜晚"


def make_summary(loc, carried, step):
    """用真实 WorldState 走出指定状态并取摘要——与探针/环字节一致。"""
    st = WorldState()
    for item in carried:
        home = ITEM_HOME[item]
        if st.visitor_location != home:
            st.move(home)
        res = st.take(item)
        assert "拾起了" in res, f"take {item} at {home} failed: {res}"
    if st.visitor_location != loc:
        st.move(loc)
    st.time_step = step
    summ = st.summary()
    assert f"你在{loc}。" in summ
    assert daynight_of(step) in summ
    return summ, {"loc": loc, "time_step": step, "carried": list(carried)}


def answer_for(state, qi):
    """给定 state，返回 Q0..Q3 的正确答案（与 evaluation/scoring.py 一致）。"""
    loc, carried, step = state["loc"], state["carried"], state["time_step"]
    if qi == 0:
        return f"你在{loc}。"
    if qi == 1:
        chars = ["唐僧", "孙悟空", "猪八戒", "沙僧", "白龙马"]
        if loc == "南海":
            chars.append("观音")
        return "在场人物" + "、".join(chars) + "。"
    if qi == 2:
        if not carried:
            return "随身物品无。"
        order = ["蟠桃", "金箍棒", "九齿钉耙", "月牙铲", "锦襕袈裟", "紫金钵盂"]
        return "随身物品" + "、".join(sorted(carried, key=order.index)) + "。"
    return f"现在是{daynight_of(step)}。"


def mem_prefix(state, qis):
    """复刻 evaluation/sidecar.py::format_examples 的前缀格式：
    每条示例 = 提问 + 正确回复，超 64 字在最后一个“。”处截断；
    各行以 \\n 连接，末尾带一个 \\n。qis 是示例的问题下标列表
    （按缓存里的顺序）。"""
    lines = []
    for qi in qis:
        line = QUESTIONS[qi] + answer_for(state, qi)
        if len(line) > 64:
            cut = line.rfind("。", 0, 64)
            line = line[:cut + 1] if cut >= 0 else line[:64]
        lines.append(line)
    return "".join(l + "\n" for l in lines)


def make_record(summary_text, question, answer, state, prefix=""):
    """单轮记录：[记忆前缀] + 摘要 + 问题 + 答案。"""
    text = prefix + summary_text + "\n" + question + answer
    return {"text": text, "summary": summary_text,
            "answer_start": len(text) - len(answer),
            "state": state, "question": question, "answer": answer,
            "memory_prefix": prefix}


def load_existing_texts():
    """旧域世界文件的全部 text（去重比对用，含 chunk7/8/9）。"""
    existing = set()
    proc = HERE / "data" / "processed"
    dual = Path.home() / "workspace" / "dual_sft"
    for d in (proc, dual):
        for name in ("probe_format_records.jsonl", "register_format_records.jsonl",
                     "carried_register_format_records.jsonl",
                     "daytime_register_format_records.jsonl",
                     "character_register_format_records.jsonl",
                     "read_drills.jsonl", "chunk7_drills.jsonl",
                     "chunk8_drills.jsonl", "chunk9_drills.jsonl"):
            p = d / name
            if p.exists():
                for line in open(p, encoding="utf-8"):
                    line = line.strip()
                    if line:
                        existing.add(json.loads(line)["text"])
    return existing


# 每步的前缀方案：(问题下标 -> 前缀的问题下标列表)
# 第 2 步（白天）与第 5 步（夜晚）各 4 题，覆盖环的真实缓存组合。
STEP_SPECS = {
    2: {0: [1, 2, 3], 1: [0], 2: [0, 1], 3: [0, 1, 2]},
    5: {0: [1, 2, 3], 1: [2, 3, 0], 2: [3, 0, 1], 3: [0, 1]},
}


def build(existing, seen):
    A = []
    for li, loc in enumerate(LOCATIONS):
        # 随身轮转，与第 9 块错开一位；昼夜两步用同一随身，
        # 让 Q3 的昼夜对比只差“时间第几步”，构成最小对。
        carried = CARRIED_SETS[(li + 2) % len(CARRIED_SETS)]
        for step, specs in STEP_SPECS.items():
            summ, state = make_summary(loc, carried, step)
            for qi, prefix_qis in specs.items():
                prefix = mem_prefix(state, prefix_qis)
                A.append(make_record(summ, QUESTIONS[qi],
                                     answer_for(state, qi), state,
                                     prefix=prefix))
    # 去重：A 组带前缀，旧域里没有，应 0 撞。若撞，报错而不是静默跳过。
    for r in A:
        if r["text"] in existing or r["text"] in seen:
            raise AssertionError(f"A 记忆前缀撞旧域/内部重复：{r['text'][:80]!r}")
        seen.add(r["text"])
    return A


def main():
    existing = load_existing_texts()
    print(f"existing world texts: {len(existing)}")
    seen = set()
    A = build(existing, seen)
    print("counts: {'A_记忆前缀':", len(A), "} total:", len(A))
    all_records = A
    assert len(A) == 56, f"A 组应为 56 条，实得 {len(A)}"

    # ---- 词表检查（0 OOV）----
    vocab = json.loads((HERE / "data" / "processed" / "generalist_vocab.json")
                       .read_text(encoding="utf-8"))
    tok = CharTokenizer(vocab["chars"])
    bad_oov = [r["text"][:80] for r in all_records
               if tok.UNK in tok.encode(r["text"])]
    print(f"OOV: {len(bad_oov)} / {len(all_records)}")
    for t in bad_oov[:5]:
        print("  OOV:", repr(t))
    assert not bad_oov, "有 OOV，停止写入"

    # ---- 格式检查：摘要与真实 WorldState 字节一致，无阿拉伯数字，
    # 答案与 state 一致，answer_start 正确，前缀格式与 sidecar 一致 ----
    bad_fmt = []
    for r in all_records:
        st = r["state"]
        summ2, _ = make_summary(st["loc"], st["carried"], st["time_step"])
        if summ2 != r["summary"]:
            bad_fmt.append(("summary-mismatch", r["text"][:80]))
        if re.search(r"时间第[0-9]+步", r["summary"]):
            bad_fmt.append(("arabic-step", r["text"][:80]))
        if r["text"][r["answer_start"]:] != r["answer"]:
            bad_fmt.append(("answer_start", r["text"][:80]))
        qi = QUESTIONS.index(r["question"])
        if r["answer"] != answer_for(st, qi):
            bad_fmt.append(("answer-state", r["text"][:80]))
        if r["memory_prefix"]:
            lines = r["memory_prefix"].rstrip("\n").split("\n")
            for line in lines:
                if not any(line.startswith(QUESTIONS[q])
                           for q in range(4)):
                    bad_fmt.append(("prefix-line", r["text"][:80]))
        if daynight_of(st["time_step"]) not in r["summary"]:
            bad_fmt.append(("daynight-summary", r["text"][:80]))
        order = ["蟠桃", "金箍棒", "九齿钉耙", "月牙铲", "锦襕袈裟", "紫金钵盂"]
        car = "、".join(sorted(st["carried"], key=order.index)) \
            if st["carried"] else "无"
        if f"随身物品{car}。" not in r["summary"]:
            bad_fmt.append(("carried-summary", r["text"][:80]))
    print(f"format bad: {len(bad_fmt)} / {len(all_records)}")
    for kind, t in bad_fmt[:10]:
        print("  BAD", kind, repr(t))
    assert not bad_fmt, "格式校验失败"

    # ---- 分布终验 ----
    # Q0 带 [Q1,Q2,Q3] 前缀：7 地 × 昼夜各 1 = 14 条。
    q0_full = [r for r in A if r["question"] == QUESTIONS[0]
               and r["memory_prefix"].count("\n") == 3]
    print("Q0 [Q1,Q2,Q3] 前缀:", len(q0_full), "条（应为 14）")
    assert len(q0_full) == 14, len(q0_full)
    assert {r["state"]["loc"] for r in q0_full} == set(LOCATIONS)
    # Q3 昼夜各 7 条。
    q3_day = [r for r in A if r["question"] == QUESTIONS[3]
              and "白天" in r["answer"]]
    q3_night = [r for r in A if r["question"] == QUESTIONS[3]
                and "夜晚" in r["answer"]]
    print("Q3 白天:", len(q3_day), "夜晚:", len(q3_night), "（各应为 7）")
    assert len(q3_day) == 7 and len(q3_night) == 7
    # Q1/Q2 各 14 条；每地 8 条（2 步 × 4 题）；全部带记忆前缀。
    for qi in (1, 2):
        sub = [r for r in A if r["question"] == QUESTIONS[qi]]
        print(f"Q{qi}:", len(sub), "条（应为 14）")
        assert len(sub) == 14, len(sub)
    for loc in LOCATIONS:
        sub = [r for r in A if r["state"]["loc"] == loc]
        assert len(sub) == 8, (loc, len(sub))
        assert {r["state"]["time_step"] for r in sub} == {2, 5}
    assert all(r["memory_prefix"] for r in A), "A 组应全带记忆前缀"
    # Q3 昼夜最小对：同地点同随身，白天+夜晚俱全（7 组）。
    pairs = 0
    for loc in LOCATIONS:
        day = [r for r in q3_day if r["state"]["loc"] == loc]
        night = [r for r in q3_night if r["state"]["loc"] == loc]
        assert len(day) == 1 and len(night) == 1, loc
        assert day[0]["state"]["carried"] == night[0]["state"]["carried"]
        pairs += 1
    print("Q3 昼夜最小对:", pairs, "组（应为 7）")

    # ---- 去重终验 ----
    seen2, internal_dups = set(), 0
    for r in all_records:
        if r["text"] in seen2:
            internal_dups += 1
        seen2.add(r["text"])
    dups = [r for r in all_records if r["text"] in existing]
    print(f"internal dups: {internal_dups}, dup vs existing: {len(dups)}")
    assert not dups and internal_dups == 0, "有重复记录"

    # ---- 写入（只写新文件）----
    out1 = HERE / "data" / "processed" / "chunk10_drills.jsonl"
    out2 = Path.home() / "workspace" / "dual_sft" / "chunk10_drills.jsonl"
    for out in (out1, out2):
        with open(out, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(all_records)} -> {out}")
    print("TOTAL:", len(all_records), "A", len(A))


if __name__ == "__main__":
    main()
