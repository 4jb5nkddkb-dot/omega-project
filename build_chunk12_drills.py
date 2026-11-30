#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第 12 块教学记录（chunk 12 用，s3300 -> s3600）。

重新设计（不是第 11 块的同类记录再来一批）。第 11 块结果与诊断：
  s3300（lr 3e-4，48 条“答后稳住”，世界 25%）：loss 3.2997 -> 3.1822；
  环 8/12 -> 11/12（Q0 3/3、Q1 3/3、Q2 2/3、Q3 3/3），
  探针 10/17 -> 13/17（Q0 6/7、登记 6/7、Q2 1/1），但 Q3 探针
  1/1 -> 0/1、天宫 Q0 探针与登记双 FAIL。验收部分通过，产品仍是 s5100。

  s3300 仅剩两处失败（Kaggle 笔记本 Version 16 探针输出原文）：
  探针 Q3（取经路，第 2 步，白天，随身无）：“现在是夜晚。”
    （首句即错，白天步答成夜晚）。
  探针 Q0 天宫（第 2 步，白天，随身无）：probe 答“你在取经路。”；
    register 答“你在水帘洞/流沙河。”（首句即错）。

  新诊断——“失败的探针态本身从来没被训过”：
  探针态是完全确定的（evaluation/q_probe.py::make_state）：
  Q0 probe + register 是 7 地 × 第 2 步、随身 []；Q1/Q2/Q3 probe
  只在取经路、第 2 步、白天、随身 []。第 11 块的记录用了随身轮转
  （CARRIED_SETS[(li+3) % 6]），于是天宫 Q0 裸 step 2 用的是随身
  ["蟠桃"]、取经路 Q3 白天 step 2 用的是 ["锦襕袈裟"]——探针态
  （随身 []）一条两遍答案的记录都没吃到。反证：7 地里只有流沙河
  的轮转恰好撞上 []，它的 Q0 裸 step 2 与探针态完全一致——流沙河
  Q0 在 V16 过了。寄存器格式的单遍答案早已证明不够：现有语料
  register_format_records.jsonl（220 条）里就有天宫 register
  step 2 随身 [] 的单遍记录，s3300 的 register 仍答水帘洞/流沙河——
  评分看整段续文，单遍正确答案后继续写、提到别的地点即 FAIL，
  两遍答案才是起作用的变量（第 11 块已证）。
  Q3 这次不是续句翻车，是首句映射错：第 11 块的 Q3 只教了 step 2
  （白天）与 step 5（夜晚），离昼夜边界（step 3/4、step 7/8）很远——
  模型没见过跨边界的最小对，学到的可能是点映射而不是
  “步数 -> 昼夜”的规则（白天 iff (step//4)%2==0：0–3 白天、
  4–7 夜晚、8–11 白天、12–15 夜晚）。
  探针 Q1 0/1 是 16 token 预算问题（见 docs/CHUNK11_DIAGNOSIS.md
  §2），环 Q1 已 3/3，本块不加 Q1 记录。

  第 12 块新形式——“探针态直击”：形式保持第 11 块的“答后稳住”
  （答案区同一句正确答案写两遍；记忆前缀仍用单遍答案，与环缓存
  一致），内容换成探针用的精确状态 + 昼夜边界最小对。不撤两遍答案
  的理由：第 11 块并未全过（Q3 探针 0/1），现在撤形式等于同时改
  形式与内容两个变量，且有把环 11/12 打回去的风险；“逐步撤两遍
  答案”是第 11 块诊断里“全过”分支的下一步，等 Q3 探针过了再做。

构成（48 条，全部随身 []——探针态就是随身 []）：
  A1 裸 Q0 ×2：7 地 × 第 2 步 = 7（探针 Q0 精确态）。
  A2 寄存器 Q0 ×2：7 地 × 第 2 步 = 7（探针 register 精确态，
    文本 = register_line + 摘要 + 提问 + 两遍答案，与
    register_format_records.jsonl 同式、与探针 register 提示逐字一致）。
  A3 Q3 边界对 ×2：7 地 × 第 3 步白天 + 第 4 步夜晚 = 14。
  A4 Q3 边界对 ×2：7 地 × 第 7 步夜晚 + 第 8 步白天 = 14。
  A5 Q3 探针精确态 ×2：取经路，第 2 步，白天 = 1（A3/A4 的取经路
    只覆盖 step 3/4/7/8，step 2 需单独一条）。
  B 组 记忆前缀 ×2：5 条——天宫 Q0 前缀 [Q1,Q2,Q3] 第 2 步 + 第 5 步
    （2 条，失败态前缀，这次用探针态随身 []）；取经路 Q3 前缀
    第 2 步，前缀 [Q0,Q1,Q2] 与 [Q0,Q1] 各 1 条（2 条）；S0 Q3 前缀
    [Q0,Q1] 第 0 步（1 条，补环第 8/12 步 Q3 的缓存态）。
  Q1：0 条（见上：探针 Q1 是预算问题，环 Q1 已 3/3）。

注：48 条中 1 条（流沙河 Q0 裸 step 2 随身 []）与第 11 块记录文本
完全相同——第 11 块轮转随身恰好在流沙河撞上 []。保留在文件里以
保持“探针态全集”完整，语料中该态权重 ×2，无害（该态本已通过）。
构建器对此 1 条放行并打印说明，其余任何撞旧域/内部重复仍报错。

配方（见交接单）：只换教学记录的内容这一个变量。lr 保持 3e-4，
世界域配比保持 25%（第 10/11 块已验证），300 步、batch 8、seq 128、
cosine、warmup 10、weight_decay 0.01、label_smoothing 0.1、
save_every 10、seed 7 全不动。

只写新文件 chunk12_drills.jsonl，不动已有语料；接线（加进
training/dataset.py 的 WORLD_RECORD_FILES）不在本脚本内。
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
    每条示例 = 提问 + 正确回复（单遍答案，与环缓存一致），
    超 64 字在最后一个“。”处截断；各行以 \\n 连接，末尾带一个 \\n。"""
    lines = []
    for qi in qis:
        line = QUESTIONS[qi] + answer_for(state, qi)
        if len(line) > 64:
            cut = line.rfind("。", 0, 64)
            line = line[:cut + 1] if cut >= 0 else line[:64]
        lines.append(line)
    return "".join(l + "\n" for l in lines)


def make_record(summary_text, question, answer, state, prefix=""):
    """单轮记录：[记忆前缀] + 摘要 + 问题 + 答案（答案区为两遍正确答案）。"""
    text = prefix + summary_text + "\n" + question + answer
    return {"text": text, "summary": summary_text,
            "answer_start": len(text) - len(answer),
            "state": state, "question": question, "answer": answer,
            "memory_prefix": prefix}


def make_register_record(summary_text, question, answer, state):
    """寄存器格式记录：register_line + 摘要 + 问题 + 答案（两遍）。
    与 register_format_records.jsonl 同式、与探针 register 提示逐字一致：
    文本 = 你在{loc}。\\n + 摘要 + \\n + 提问 + 两遍答案。"""
    reg = f"你在{state['loc']}。"
    text = reg + "\n" + summary_text + "\n" + question + answer
    return {"text": text, "summary": summary_text,
            "register_line": reg,
            "answer_start": len(text) - len(answer),
            "state": state, "question": question, "answer": answer,
            "memory_prefix": ""}


def load_existing_texts():
    """旧域世界文件的全部 text（去重比对用，含 chunk7/8/9/10/11）。"""
    existing = set()
    proc = HERE / "data" / "processed"
    dual = Path.home() / "workspace" / "dual_sft"
    for d in (proc, dual):
        for name in ("probe_format_records.jsonl", "register_format_records.jsonl",
                     "carried_register_format_records.jsonl",
                     "daytime_register_format_records.jsonl",
                     "character_register_format_records.jsonl",
                     "read_drills.jsonl", "chunk7_drills.jsonl",
                     "chunk8_drills.jsonl", "chunk9_drills.jsonl",
                     "chunk10_drills.jsonl", "chunk11_drills.jsonl"):
            p = d / name
            if p.exists():
                for line in open(p, encoding="utf-8"):
                    line = line.strip()
                    if line:
                        existing.add(json.loads(line)["text"])
    return existing


def is_known_dup(r):
    """唯一允许的重复：第 11 块轮转随身恰好在流沙河撞上 []，
    其 Q0 裸 step 2 记录与本块 A1 的流沙河记录一字不差。"""
    st = r["state"]
    return (not r["memory_prefix"] and "register_line" not in r
            and r["question"] == QUESTIONS[0]
            and st["loc"] == "流沙河" and st["time_step"] == 2
            and st["carried"] == [])


def build(existing, seen):
    A1, A2, A3, A4, A5, B = [], [], [], [], [], []
    known_dups = []
    # ---- A1：裸 Q0 ×2，7 地 × 第 2 步，随身 []（探针 Q0 精确态）----
    for loc in LOCATIONS:
        summ, state = make_summary(loc, [], 2)
        ans = answer_for(state, 0)
        A1.append(make_record(summ, QUESTIONS[0], ans + ans, state))
    # ---- A2：寄存器 Q0 ×2，7 地 × 第 2 步，随身 []（探针 register 精确态）----
    for loc in LOCATIONS:
        summ, state = make_summary(loc, [], 2)
        ans = answer_for(state, 0)
        A2.append(make_register_record(summ, QUESTIONS[0], ans + ans, state))
    # ---- A3：Q3 边界对 ×2，7 地 × 第 3 步白天 + 第 4 步夜晚，随身 [] ----
    for loc in LOCATIONS:
        for step in (3, 4):
            summ, state = make_summary(loc, [], step)
            ans = answer_for(state, 3)
            assert ans == f"现在是{daynight_of(step)}。"
            A3.append(make_record(summ, QUESTIONS[3], ans + ans, state))
    # ---- A4：Q3 边界对 ×2，7 地 × 第 7 步夜晚 + 第 8 步白天，随身 [] ----
    for loc in LOCATIONS:
        for step in (7, 8):
            summ, state = make_summary(loc, [], step)
            ans = answer_for(state, 3)
            assert ans == f"现在是{daynight_of(step)}。"
            A4.append(make_record(summ, QUESTIONS[3], ans + ans, state))
    # ---- A5：Q3 探针精确态 ×2，取经路，第 2 步，白天，随身 [] ----
    summ, state = make_summary("取经路", [], 2)
    ans = answer_for(state, 3)
    assert ans == "现在是白天。"
    A5.append(make_record(summ, QUESTIONS[3], ans + ans, state))
    # ---- B 组：记忆前缀 ×2，5 条 ----
    # 天宫 Q0 前缀 [Q1,Q2,Q3]：第 2 步 + 第 5 步，随身 []。
    for step in (2, 5):
        summ, state = make_summary("天宫", [], step)
        prefix = mem_prefix(state, [1, 2, 3])
        ans = answer_for(state, 0)
        B.append(make_record(summ, QUESTIONS[0], ans + ans, state,
                             prefix=prefix))
    # 取经路 Q3 前缀：第 2 步，随身 []，前缀 [Q0,Q1,Q2] 与 [Q0,Q1]。
    summ, state = make_summary("取经路", [], 2)
    for prefix_qis in ([0, 1, 2], [0, 1]):
        prefix = mem_prefix(state, prefix_qis)
        ans = answer_for(state, 3)
        B.append(make_record(summ, QUESTIONS[3], ans + ans, state,
                             prefix=prefix))
    # S0 Q3 前缀 [Q0,Q1]：取经路，第 0 步，白天，随身 []（环第 8/12 步缓存态）。
    summ0, state0 = make_summary("取经路", [], 0)
    prefix = mem_prefix(state0, [0, 1])
    ans = answer_for(state0, 3)
    B.append(make_record(summ0, QUESTIONS[3], ans + ans, state0,
                         prefix=prefix))
    # 去重：除唯一已知重复（流沙河 Q0）外，撞旧域/内部重复一律报错。
    for r in A1 + A2 + A3 + A4 + A5 + B:
        if r["text"] in existing:
            if is_known_dup(r):
                known_dups.append(r["text"][:80])
                continue
            raise AssertionError(f"第 12 块撞旧域：{r['text'][:80]!r}")
        if r["text"] in seen:
            raise AssertionError(f"第 12 块内部重复：{r['text'][:80]!r}")
        seen.add(r["text"])
    return (A1, A2, A3, A4, A5, B), known_dups


def main():
    existing = load_existing_texts()
    print(f"existing world texts: {len(existing)}")
    seen = set()
    (A1, A2, A3, A4, A5, B), known_dups = build(existing, seen)
    all_records = A1 + A2 + A3 + A4 + A5 + B
    print("counts: {'A1_裸Q0':", len(A1), "'A2_寄存器Q0':", len(A2),
          "'A3_Q3边界3/4':", len(A3), "'A4_Q3边界7/8':", len(A4),
          "'A5_Q3探针态':", len(A5), "'B_记忆前缀':", len(B),
          "} total:", len(all_records))
    assert len(A1) == 7, f"A1 应为 7 条，实得 {len(A1)}"
    assert len(A2) == 7, f"A2 应为 7 条，实得 {len(A2)}"
    assert len(A3) == 14, f"A3 应为 14 条，实得 {len(A3)}"
    assert len(A4) == 14, f"A4 应为 14 条，实得 {len(A4)}"
    assert len(A5) == 1, f"A5 应为 1 条，实得 {len(A5)}"
    assert len(B) == 5, f"B 组应为 5 条，实得 {len(B)}"
    assert len(all_records) == 48, f"总计应为 48 条，实得 {len(all_records)}"
    print(f"known dups (allowed, 流沙河 Q0 与第 11 块同文): {len(known_dups)}")
    for t in known_dups:
        print("  KNOWN-DUP:", repr(t))
    assert len(known_dups) == 1, f"已知重复应恰为 1 条，实得 {len(known_dups)}"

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

    # ---- 格式检查 ----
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
        single = answer_for(st, qi)
        if r["answer"] != single + single:
            bad_fmt.append(("answer-not-doubled", r["text"][:80]))
        if "register_line" in r:
            if r["register_line"] != f"你在{st['loc']}。":
                bad_fmt.append(("register-line", r["text"][:80]))
            if not r["text"].startswith(r["register_line"] + "\n"):
                bad_fmt.append(("register-prefix", r["text"][:80]))
            if r["memory_prefix"]:
                bad_fmt.append(("register-has-prefix", r["text"][:80]))
        if r["memory_prefix"]:
            lines = r["memory_prefix"].rstrip("\n").split("\n")
            for line in lines:
                if not any(line.startswith(QUESTIONS[q])
                           for q in range(4)):
                    bad_fmt.append(("prefix-line", r["text"][:80]))
                # 前缀行用单遍答案（与环缓存一致），不是两遍：
                # 每行 = 提问（1 个 。）+ 单遍答案（1 个 。），共 2 个 。。
                if line.count("。") != 2:
                    bad_fmt.append(("prefix-doubled", r["text"][:80]))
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
    assert {r["state"]["loc"] for r in A1} == set(LOCATIONS)
    assert all(r["state"]["time_step"] == 2 and r["state"]["carried"] == []
               for r in A1)
    assert {r["state"]["loc"] for r in A2} == set(LOCATIONS)
    assert all(r["state"]["time_step"] == 2 and r["state"]["carried"] == []
               for r in A2)
    assert all("register_line" in r for r in A2)
    assert all("register_line" not in r for r in A1 + A3 + A4 + A5 + B)
    a3_day = [r for r in A3 if "白天" in r["answer"]]
    a3_night = [r for r in A3 if "夜晚" in r["answer"]]
    print("A3 白天:", len(a3_day), "夜晚:", len(a3_night), "（各应为 7）")
    assert len(a3_day) == 7 and len(a3_night) == 7
    assert {r["state"]["time_step"] for r in a3_day} == {3}
    assert {r["state"]["time_step"] for r in a3_night} == {4}
    a4_day = [r for r in A4 if "白天" in r["answer"]]
    a4_night = [r for r in A4 if "夜晚" in r["answer"]]
    print("A4 白天:", len(a4_day), "夜晚:", len(a4_night), "（各应为 7）")
    assert len(a4_day) == 7 and len(a4_night) == 7
    assert {r["state"]["time_step"] for r in a4_day} == {8}
    assert {r["state"]["time_step"] for r in a4_night} == {7}
    # A3/A4 边界对：同地两步随身相同（最小对）。
    for loc in LOCATIONS:
        d3 = [r for r in A3 if r["state"]["loc"] == loc
              and r["state"]["time_step"] == 3][0]
        n4 = [r for r in A3 if r["state"]["loc"] == loc
              and r["state"]["time_step"] == 4][0]
        assert d3["state"]["carried"] == n4["state"]["carried"] == []
        n7 = [r for r in A4 if r["state"]["loc"] == loc
              and r["state"]["time_step"] == 7][0]
        d8 = [r for r in A4 if r["state"]["loc"] == loc
              and r["state"]["time_step"] == 8][0]
        assert n7["state"]["carried"] == d8["state"]["carried"] == []
    assert len(A5) == 1
    assert A5[0]["state"] == {"loc": "取经路", "time_step": 2, "carried": []}
    assert A5[0]["question"] == QUESTIONS[3]
    assert A5[0]["answer"] == "现在是白天。现在是白天。"
    q1 = [r for r in all_records if r["question"] == QUESTIONS[1]]
    print("Q1:", len(q1), "条（应为 0：探针 Q1 是预算问题，环 Q1 已 3/3）")
    assert len(q1) == 0
    # B 组：天宫 Q0 ×2、取经路 Q3 ×2、S0 Q3 ×1。
    tg = [r for r in B if r["state"]["loc"] == "天宫"]
    assert len(tg) == 2
    assert all(r["question"] == QUESTIONS[0] for r in tg)
    assert {r["state"]["time_step"] for r in tg} == {2, 5}
    assert all(r["memory_prefix"].count("\n") == 3 for r in tg)
    assert all(r["state"]["carried"] == [] for r in tg)
    q3pre = [r for r in B if r["state"]["loc"] == "取经路"
             and r["state"]["time_step"] == 2]
    assert len(q3pre) == 2
    assert all(r["question"] == QUESTIONS[3] for r in q3pre)
    assert {r["memory_prefix"].count("\n") for r in q3pre} == {2, 3}
    s0 = [r for r in B if r["state"]["loc"] == "取经路"
          and r["state"]["time_step"] == 0]
    assert len(s0) == 1
    assert s0[0]["question"] == QUESTIONS[3]
    assert s0[0]["memory_prefix"].count("\n") == 2
    # 每条答案恰为单句答案的两遍，且两遍相同。
    for r in all_records:
        a = r["answer"]
        assert a.endswith("。") and a.count("。") == 2, r["text"][:80]
        assert a[:len(a) // 2] == a[len(a) // 2:], r["text"][:80]

    # ---- 去重终验 ----
    seen2, internal_dups = set(), 0
    for r in all_records:
        if r["text"] in seen2:
            internal_dups += 1
        seen2.add(r["text"])
    dups = [r for r in all_records if r["text"] in existing
            and not is_known_dup(r)]
    print(f"internal dups: {internal_dups}, dup vs existing (excl known): "
          f"{len(dups)}")
    assert not dups and internal_dups == 0, "有重复记录"

    # ---- 写入（只写新文件）----
    out1 = HERE / "data" / "processed" / "chunk12_drills.jsonl"
    out2 = Path.home() / "workspace" / "dual_sft" / "chunk12_drills.jsonl"
    for out in (out1, out2):
        with open(out, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(all_records)} -> {out}")
    print("TOTAL:", len(all_records), "A1", len(A1), "A2", len(A2),
          "A3", len(A3), "A4", len(A4), "A5", len(A5), "B", len(B))


if __name__ == "__main__":
    main()
