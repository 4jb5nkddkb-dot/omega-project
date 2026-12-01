#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 警告：本脚本是第 11 块的历史生成器，仍按清理前的旧格式生成记录
# （答案区两遍正确答案；Q1 人名顺序已在下方 answer_for 里修正为
# canonical 孙悟空-first）。请勿直接重跑本脚本生成新记录——重跑会
# 造出与清理后全库冲突的双句答案与旧顺序 Q1 前缀。
# 如需生成同类记录，参照 chunk14_prep_draft/build_chunk14.py 的单句格式。
"""生成第 11 块教学记录（chunk 11 用，s3000 -> s3300）。

重新设计（不是第 10 块的同类记录再来一批）。第 10 块结果与诊断：
  s3000（lr 3e-4，56 条记忆前缀，世界 25%）：loss 3.5470 -> 3.2997；
  环 7/12 -> 8/12（Q0 1/3->2/3、Q1 回到 3/3、Q3 1/3->2/3），
  但探针退了：Q0 5/7->4/7、Q2 1/1->0/1、TOTAL 11/17->10/17。
  验收部分通过，产品仍是 s5100。

  s3000 逐条失败清单（取自 Kaggle 笔记本 Version 13 的 cell 60 输出，
  不是推测）：
  探针 Q0：水帘洞 probe+register 答“你在高老庄。”；南海 probe
    “你在南海。你在高老庄。”（首句对，续句翻车）；天宫 probe+register
    答“你在取经路。”。Q0 probe 4/7，register 5/7。
  探针 Q2（取经路，空随身，可见锦襕袈裟）：“随身物品无。随身物品
    锦襕袈裟。”（首句对，续句把可见物品当随身）。
  探针 Q1（取经路）：0/1——但这是生成预算问题，不是知识问题：
    完整答案“在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。”共 22 字，
    探针 max_new=16 token（字级词表一字一 token），16 字只够生成到
    “……猪八戒、沙”就截断，缺沙僧、白龙马；Q1 0/1 是 s1500 以来的
    老样子（见 docs/CHUNK8_DIAGNOSIS.md）。环 Q1 用 max_new=24，
    已是 3/3。本块不加 Q1 记录，不追探针 Q1。
  环（冻结 S0：取经路，第 0 步，白天，随身无，可见无）：
    步 3 Q2“随身物品无。随身物品锦襕袈裟。”；步 5 Q0“你在水帘洞。”；
    步 8 Q3“现在是白天。现在是白天。现在是夜晚。”；
    步 11 Q2“随身物品锦襕袈裟。”。环 8/12，Q2 1/3。
  因果：步 3 水帘洞问 Q0 答高老庄；步 9 取经路问 Q0 答水帘洞；
    步 12 南海问 Q0“你在南海。你在南海。你在高老庄。”。
    因果 Q0 4/7、到达叙述 5/5 持平。

  新诊断——“首句对、续句翻车”是本块的主导失败形态：
  11 个失败答案里至少 5 个首句正确、续句自相矛盾（南海探针 Q0、
  探针 Q2、环步 3 Q2、环步 8 Q3、因果步 12 Q0）。机制：
  (a) 评分看整段续文（evaluation/scoring.py）：Q0 续文里出现任一
      别的地点即 FAIL；Q2 空随身续文里出现任一物品名即 FAIL；
      Q3 续文里出现对面的昼夜词即 FAIL——首句答对不够，续句
      不能翻车。(b) 生成不停：字级词表无 BOS/EOS，
      generate() 默认 stop_on_eos=False，探针固定生成 16 token、
      环 24 token，答完一句模型必定续写；训练记录的答案区只到
      第一句为止，答案之后没有任何 loss 信号教它“稳住”。
  所以第 10 块“记忆前缀做大”修了环却没修探针：探针是裸格式，
  第 10 块 56 条全带记忆前缀，裸格式的水帘洞/天宫/南海 Q0
  一条没补——第 10 块“裸记录 0 条”的前提（探针 Q0 已 5/7）
  现在已不成立（4/7）。

  第 11 块新形式——“答后稳住”：答案区写两遍正确答案
  （同一句答两次，如“你在水帘洞。你在水帘洞。”），只改答案区，
  其余与第 10 块同一套（真实 WorldState 摘要、中文数字）。
  算账（字级词表，一字一 token）：
  - Q0 两遍 = 12 字：探针 16 token 窗口内续写到第 13 字才进
    “\\n世界状态”，摘要里只有真地点，无别的地点名——安全。
  - Q2 空随身两遍 = 12 字：16 token 窗口在“世界状态”三字处
    截断，碰不到可见物品名；环 24 token 窗口在 S0（可见无）
    也碰不到物品名——安全。
  - Q3 两遍 = 12 字：续写进摘要只见到真昼夜词——安全。
  记忆前缀仍用单遍答案（与 chunk9/10 同式，也与环缓存里存的
  实际回复一致）；只有记录自身的答案区是两遍。
  风险与护栏：两遍答案可能让模型在游戏里也复读答案——
  但 s3000 自己的南海 register 已是三遍重复且判 PASS，
  复读正确句比自相矛盾好；验收若见环 Q1/Q3 退化或因果到达
  叙述退化，说明复读扩散了，下一块撤回此形式。

构成（48 条）：
  A 组 裸格式 42 条（补第 10 块没补的裸格式，专盯失败态）：
  - Q0 裸 ×2：7 地 × 第 2 步（白天）= 7；7 地 × 第 5 步（夜晚）= 7
    （夜晚是护栏，不只教白天）。
  - Q2 空随身 ×2：7 地 × 第 2 步白天，随身 [] = 7（每地可见物品
    都是陷阱：可见物品名一出现即 FAIL）。
  - Q2 非空随身 ×2：7 地 × 第 2 步，随身轮转一位 = 7（护栏：
    别教成“永远答无”）。
  - Q3 ×2：7 地 × 第 2 步白天 = 7；7 地 × 第 5 步夜晚 = 7。
  B 组 记忆前缀 6 条：
  - S0（取经路，第 0 步，白天，随身无——冻结环的真实态）：
    Q0 前缀 [Q1,Q2,Q3]、Q2 前缀 [Q0,Q1]、Q3 前缀 [Q0,Q1,Q2] = 3。
  - 失败态 Q0 前缀 [Q1,Q2,Q3]：水帘洞/天宫/南海 × 第 2 步白天 = 3。
  Q1：0 条（见上：探针 Q1 是预算问题，环 Q1 已 3/3）。

配方（见交接单）：只换教学记录这一个变量。lr 保持 3e-4，
世界域配比保持 25%（第 10 块已验证），300 步、batch 8、seq 128、
cosine、warmup 10、weight_decay 0.01、label_smoothing 0.1、
save_every 10、seed 7 全不动。

只写新文件 chunk11_drills.jsonl，不动已有语料；接线（加进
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

# 6 组随身，与第 6/7/8/9/10 块同一套；轮转错开一位（第 10 块用 +2）。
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
        chars = ["孙悟空", "唐僧", "猪八戒", "沙僧", "白龙马"]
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


def load_existing_texts():
    """旧域世界文件的全部 text（去重比对用，含 chunk7/8/9/10）。"""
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
                     "chunk10_drills.jsonl"):
            p = d / name
            if p.exists():
                for line in open(p, encoding="utf-8"):
                    line = line.strip()
                    if line:
                        existing.add(json.loads(line)["text"])
    return existing


def build(existing, seen):
    A, B = [], []
    # ---- A 组：裸格式 42 条 ----
    for li, loc in enumerate(LOCATIONS):
        carried = CARRIED_SETS[(li + 3) % len(CARRIED_SETS)]
        # Q0 裸 ×2：第 2 步白天 + 第 5 步夜晚。
        for step in (2, 5):
            summ, state = make_summary(loc, carried, step)
            ans = answer_for(state, 0)
            A.append(make_record(summ, QUESTIONS[0], ans + ans, state))
        # Q2 空随身 ×2：第 2 步白天，随身 []（可见物品是陷阱）。
        summ, state = make_summary(loc, [], 2)
        ans = answer_for(state, 2)
        assert ans == "随身物品无。"
        A.append(make_record(summ, QUESTIONS[2], ans + ans, state))
        # Q2 非空随身 ×2：第 2 步，轮转随身（护栏：别教成永远答无）。
        nonempty = carried if carried else ["金箍棒"]
        summ, state = make_summary(loc, nonempty, 2)
        ans = answer_for(state, 2)
        assert ans != "随身物品无。"
        A.append(make_record(summ, QUESTIONS[2], ans + ans, state))
        # Q3 ×2：第 2 步白天 + 第 5 步夜晚。
        for step in (2, 5):
            summ, state = make_summary(loc, carried, step)
            ans = answer_for(state, 3)
            A.append(make_record(summ, QUESTIONS[3], ans + ans, state))
    # ---- B 组：记忆前缀 6 条 ----
    # S0（冻结环的真实态：取经路，第 0 步，白天，随身无）。
    summ0, state0 = make_summary("取经路", [], 0)
    for qi, prefix_qis in ((0, [1, 2, 3]), (2, [0, 1]), (3, [0, 1, 2])):
        prefix = mem_prefix(state0, prefix_qis)
        ans = answer_for(state0, qi)
        B.append(make_record(summ0, QUESTIONS[qi], ans + ans, state0,
                             prefix=prefix))
    # 失败态 Q0 前缀 [Q1,Q2,Q3]：水帘洞/天宫/南海 × 第 2 步白天。
    for loc in ("水帘洞", "天宫", "南海"):
        li = LOCATIONS.index(loc)
        carried = CARRIED_SETS[(li + 3) % len(CARRIED_SETS)]
        summ, state = make_summary(loc, carried, 2)
        prefix = mem_prefix(state, [1, 2, 3])
        ans = answer_for(state, 0)
        B.append(make_record(summ, QUESTIONS[0], ans + ans, state,
                             prefix=prefix))
    # 去重：新形式（答案两遍）与旧域不应撞；若撞，报错而不是静默跳过。
    for r in A + B:
        if r["text"] in existing or r["text"] in seen:
            raise AssertionError(f"第 11 块撞旧域/内部重复：{r['text'][:80]!r}")
        seen.add(r["text"])
    return A, B


def main():
    existing = load_existing_texts()
    print(f"existing world texts: {len(existing)}")
    seen = set()
    A, B = build(existing, seen)
    all_records = A + B
    print("counts: {'A_裸':", len(A), "'B_记忆前缀':", len(B),
          "} total:", len(all_records))
    assert len(A) == 42, f"A 组应为 42 条，实得 {len(A)}"
    assert len(B) == 6, f"B 组应为 6 条，实得 {len(B)}"
    assert len(all_records) == 48, f"总计应为 48 条，实得 {len(all_records)}"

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
    q0_bare = [r for r in A if r["question"] == QUESTIONS[0]]
    print("Q0 裸 ×2:", len(q0_bare), "条（应为 14）")
    assert len(q0_bare) == 14
    assert {r["state"]["loc"] for r in q0_bare} == set(LOCATIONS)
    q2_empty = [r for r in A if r["question"] == QUESTIONS[2]
                and r["state"]["carried"] == []]
    q2_full = [r for r in A if r["question"] == QUESTIONS[2]
               and r["state"]["carried"] != []]
    print("Q2 空随身:", len(q2_empty), "非空:", len(q2_full), "（各应为 7）")
    assert len(q2_empty) == 7 and len(q2_full) == 7
    q3_day = [r for r in A if r["question"] == QUESTIONS[3]
              and "白天" in r["answer"]]
    q3_night = [r for r in A if r["question"] == QUESTIONS[3]
                and "夜晚" in r["answer"]]
    print("Q3 白天:", len(q3_day), "夜晚:", len(q3_night), "（各应为 7）")
    assert len(q3_day) == 7 and len(q3_night) == 7
    q1 = [r for r in all_records if r["question"] == QUESTIONS[1]]
    print("Q1:", len(q1), "条（应为 0：探针 Q1 是预算问题，环 Q1 已 3/3）")
    assert len(q1) == 0
    s0 = [r for r in B if r["state"]["loc"] == "取经路"
          and r["state"]["time_step"] == 0]
    assert len(s0) == 3, len(s0)
    assert {r["question"] for r in s0} == {QUESTIONS[0], QUESTIONS[2],
                                           QUESTIONS[3]}
    fail_prefix = [r for r in B if r["state"]["loc"] in ("水帘洞", "天宫", "南海")]
    assert len(fail_prefix) == 3
    assert all(r["memory_prefix"].count("\n") == 3 for r in fail_prefix)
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
    dups = [r for r in all_records if r["text"] in existing]
    print(f"internal dups: {internal_dups}, dup vs existing: {len(dups)}")
    assert not dups and internal_dups == 0, "有重复记录"

    # ---- 写入（只写新文件）----
    out1 = HERE / "data" / "processed" / "chunk11_drills.jsonl"
    out2 = Path.home() / "workspace" / "dual_sft" / "chunk11_drills.jsonl"
    for out in (out1, out2):
        with open(out, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(all_records)} -> {out}")
    print("TOTAL:", len(all_records), "A", len(A), "B", len(B))


if __name__ == "__main__":
    main()
