"""答案区 loss 掩码测试（先读后答，第 6 块开训前接线）。

测三件事（都不依赖模型，只依赖分词器 + 数据集 + loss）：
1. domain_texts(return_answer_masks=True) 的世界域掩码与逐字符
   长度一致，且 365 条 read_drills 记录都在世界域里。
2. make_batch_fn(answer_masks=...) 返回四元组；世界域行掩码
   只留答案区 token（每行 >0 个），非世界域行全 True。
3. masked_loss 只在掩码位置上算平均交叉熵（与手工重算一致），
   且与全序列 loss 不同。
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tokenizer import CharTokenizer
from training.dataset import (WORLD_RECORD_FILES, domain_texts,
                              live_corpus_paths, make_batch_fn)
from training.loss import cross_entropy_loss, masked_loss


def _tok():
    vocab = json.loads((Path(__file__).resolve().parent.parent
                        / "data" / "processed" / "generalist_vocab.json").read_text())
    return CharTokenizer(vocab["chars"])


def _drill_count():
    n = 0
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "read_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            n += 1
    return n


def _chunk7_count():
    n = 0
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk7_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            n += 1
    return n


def _chunk8_count():
    n = 0
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk8_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            n += 1
    return n


def _chunk9_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk9_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def _chunk11_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk11_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def _chunk12_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk12_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def _chunk10_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk10_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def test_world_mask_aligns_and_includes_drills():
    assert "read_drills.jsonl" in WORLD_RECORD_FILES
    assert _drill_count() == 365
    assert "chunk7_drills.jsonl" in WORLD_RECORD_FILES
    assert _chunk7_count() == 135
    assert "chunk8_drills.jsonl" in WORLD_RECORD_FILES
    assert _chunk8_count() == 133
    assert "chunk9_drills.jsonl" in WORLD_RECORD_FILES
    assert len(_chunk9_records()) == 25
    assert "chunk10_drills.jsonl" in WORLD_RECORD_FILES
    assert len(_chunk10_records()) == 56
    assert "chunk11_drills.jsonl" in WORLD_RECORD_FILES
    assert len(_chunk11_records()) == 48
    assert "chunk12_drills.jsonl" in WORLD_RECORD_FILES
    assert len(_chunk12_records()) == 48
    assert "chunk13_drills.jsonl" in WORLD_RECORD_FILES
    assert len(_chunk13_records()) == 3
    tok = _tok()
    ids, masks = domain_texts(tok, paths=live_corpus_paths(),
                              return_answer_masks=True)
    assert set(masks) == {"世界"}
    assert len(masks["世界"]) == len(ids["世界"])
    assert masks["世界"].dtype == torch.bool
    # 答案区约占世界域一半（旧记录整条计 loss，QA 记录只计答案区）
    frac = float(masks["世界"].float().mean())
    assert 0.3 < frac < 0.7, f"answer fraction {frac:.3f} out of range"


def test_batch_fn_returns_answer_mask():
    tok = _tok()
    ids, masks = domain_texts(tok, paths=live_corpus_paths(),
                              return_answer_masks=True)
    batch_fn = make_batch_fn(ids, seq_len=128, batch_size=8, seed=7,
                             answer_masks=masks)
    rng = np.random.default_rng(0)
    x, y, gt, lm = batch_fn(rng)
    assert x.shape == y.shape == gt.shape == lm.shape == (8, 128)
    assert lm.dtype == torch.bool
    world_rows = (gt[:, 0] == 0.0)
    assert int(world_rows.sum()) == 2  # 每批恰 2 行世界域（v3，世界 25%，2026-12-08 回调，s4500 诊断 D3）
    assert bool(lm[~world_rows].all()), "非世界域行掩码应全 True"
    assert int(lm[world_rows].sum()) > 0, "世界域行掩码全 False"
    assert int(lm[world_rows].sum()) < 256, "世界域行掩码全 True（未掩码；2 行 × 128 = 256）"


def test_masked_loss_only_counts_masked_positions():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 11)
    targets = torch.randint(0, 11, (2, 5))
    mask = torch.tensor([[True, False, True, False, False],
                         [False, False, True, True, False]])
    got = masked_loss(logits, targets, mask, label_smoothing=0.1)
    manual = F.cross_entropy(
        logits.reshape(-1, 11)[mask.reshape(-1)],
        targets.reshape(-1)[mask.reshape(-1)], label_smoothing=0.1)
    assert abs(float(got) - float(manual)) < 1e-6
    full = cross_entropy_loss(logits, targets, label_smoothing=0.1)
    assert abs(float(got) - float(full)) > 1e-6
    with pytest.raises(ValueError):
        masked_loss(logits, targets, torch.zeros_like(mask))


def test_chunk9_memory_prefix_format():
    """第 9 块：25 条全带记忆前缀，格式与 evaluation/sidecar.py
    的 format_examples 一致（每行 = 提问 + 正确回复，\\n 连接，
    末尾带 \\n）；S0 的 7 条覆盖环在各步的真实缓存前缀；其余
    6 地各 3 条（Q0/Q2/Q3，前缀 [Q0,Q1]）。裸 Q0/Q1/Q2/Q3 为 0 条。"""
    recs = _chunk9_records()
    assert len(recs) == 25
    questions = ["你在什么地方。", "在场人物有谁。",
                 "随身物品有什么。", "现在是白天还是夜晚。"]
    for r in recs:
        prefix = r["memory_prefix"]
        assert prefix, "第 9 块记录必须带记忆前缀"
        assert r["text"].startswith(prefix), "记录文本必须以记忆前缀开头"
        assert prefix.endswith("\n")
        for line in prefix.rstrip("\n").split("\n"):
            assert any(line.startswith(q) for q in questions), \
                f"前缀行必须以提问开头：{line!r}"
            assert line.endswith("。"), f"前缀行必须以句号结尾：{line!r}"
            assert len(line) <= 64, f"前缀行超 64 字（sidecar 截断上限）：{line!r}"
    s0 = [r for r in recs if r["state"]["loc"] == "取经路"
          and r["state"]["time_step"] == 0]
    assert len(s0) == 7
    # S0 的 7 条：Q0×1、Q1×2、Q2×2、Q3×2，且前缀覆盖环的缓存态。
    from collections import Counter
    assert Counter(r["question"] for r in s0) == Counter({
        "你在什么地方。": 1, "在场人物有谁。": 2,
        "随身物品有什么。": 2, "现在是白天还是夜晚。": 2})
    # 环第 5/9 步的 Q0 前缀必须是 [Q1,Q2,Q3] 三行。
    q0_s0 = [r for r in s0 if r["question"] == "你在什么地方。"][0]
    assert q0_s0["memory_prefix"].count("\n") == 3
    assert q0_s0["memory_prefix"].startswith("在场人物有谁。")
    others = [r for r in recs if r["state"]["loc"] != "取经路"]
    assert len(others) == 18
    for loc in ["花果山", "水帘洞", "高老庄", "流沙河", "南海", "天宫"]:
        sub = [r for r in others if r["state"]["loc"] == loc]
        assert len(sub) == 3
        assert {r["question"] for r in sub} == {
            "你在什么地方。", "随身物品有什么。", "现在是白天还是夜晚。"}


def test_chunk10_memory_prefix_format():
    """第 10 块：56 条全带记忆前缀，格式与 evaluation/sidecar.py
    的 format_examples 一致；7 地 × 昼夜（第 2 步白天/第 5 步夜晚）
    × Q0/Q1/Q2/Q3；Q0 带 [Q1,Q2,Q3] 前缀 14 条（破高老庄默认），
    Q3 昼夜最小对 7 组。"""
    recs = _chunk10_records()
    assert len(recs) == 56
    questions = ["你在什么地方。", "在场人物有谁。",
                 "随身物品有什么。", "现在是白天还是夜晚。"]
    for r in recs:
        prefix = r["memory_prefix"]
        assert prefix, "第 10 块记录必须带记忆前缀"
        assert r["text"].startswith(prefix), "记录文本必须以记忆前缀开头"
        assert prefix.endswith("\n")
        for line in prefix.rstrip("\n").split("\n"):
            assert any(line.startswith(q) for q in questions), \
                f"前缀行必须以提问开头：{line!r}"
            assert line.endswith("。"), f"前缀行必须以句号结尾：{line!r}"
            assert len(line) <= 64, f"前缀行超 64 字（sidecar 截断上限）：{line!r}"
    # 每地 8 条（2 步 × 4 题），步数只取 2（白天）与 5（夜晚）。
    for loc in ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]:
        sub = [r for r in recs if r["state"]["loc"] == loc]
        assert len(sub) == 8, (loc, len(sub))
        assert {r["state"]["time_step"] for r in sub} == {2, 5}
        assert {r["question"] for r in sub} == set(questions)
    # Q0 带 [Q1,Q2,Q3] 前缀（三行）：7 地 × 昼夜各 1 = 14 条。
    q0_full = [r for r in recs if r["question"] == "你在什么地方。"
               and r["memory_prefix"].count("\n") == 3]
    assert len(q0_full) == 14
    assert {r["state"]["loc"] for r in q0_full} == {
        "花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"}
    # Q3 昼夜各 7 条，且同地点同随身构成最小对。
    q3_day = [r for r in recs if r["question"] == "现在是白天还是夜晚。"
              and "白天" in r["answer"]]
    q3_night = [r for r in recs if r["question"] == "现在是白天还是夜晚。"
                and "夜晚" in r["answer"]]
    assert len(q3_day) == 7 and len(q3_night) == 7
    for loc in ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]:
        d = [r for r in q3_day if r["state"]["loc"] == loc]
        n = [r for r in q3_night if r["state"]["loc"] == loc]
        assert len(d) == 1 and len(n) == 1, loc
        assert d[0]["state"]["carried"] == n[0]["state"]["carried"]


def test_chunk11_answer_stability_format():
    """第 11 块：48 条，原设计答案区是正确答案的两遍（答后稳住，专盯 s3000
    “首句对、续句翻车”）；第 13 块退役双句（单双监督冲突，见
    docs/CHUNK13_DIAGNOSIS.md），现为单句。A 组裸格式 42 条（Q0 14、
    Q2 空/非空各 7、Q3 昼夜各 7），B 组记忆前缀 6 条（S0 3 条 +
    失败态 Q0 前缀 3 条）；Q1 0 条（探针 Q1 是 16 token 预算问题，
    环 Q1 已 3/3）。记忆前缀行仍用单遍答案（与环缓存一致）。"""
    recs = _chunk11_records()
    assert len(recs) == 48
    questions = ["你在什么地方。", "在场人物有谁。",
                 "随身物品有什么。", "现在是白天还是夜晚。"]
    for r in recs:
        ans = r["answer"]
        assert ans.count("。") == 1, f"答案区应恰为单句（第 13 块退役双句）：{r['text'][:80]!r}"
        assert r["text"][r["answer_start"]:] == ans
        prefix = r["memory_prefix"]
        if prefix:
            assert r["text"].startswith(prefix)
            assert prefix.endswith("\n")
            for line in prefix.rstrip("\n").split("\n"):
                assert any(line.startswith(q) for q in questions)
                assert line.endswith("。")
                assert len(line) <= 64
                # 前缀行 = 提问 + 单遍答案，共 2 个句号，不是两遍答案。
                assert line.count("。") == 2, f"前缀行不应含两遍答案：{line!r}"
    bare = [r for r in recs if not r["memory_prefix"]]
    prefixed = [r for r in recs if r["memory_prefix"]]
    assert len(bare) == 42 and len(prefixed) == 6
    assert len([r for r in bare if r["question"] == questions[0]]) == 14
    assert len([r for r in bare if r["question"] == questions[2]
                and r["state"]["carried"] == []]) == 7
    assert len([r for r in bare if r["question"] == questions[2]
                and r["state"]["carried"] != []]) == 7
    assert len([r for r in bare if r["question"] == questions[3]
                and "白天" in r["answer"]]) == 7
    assert len([r for r in bare if r["question"] == questions[3]
                and "夜晚" in r["answer"]]) == 7
    assert not [r for r in recs if r["question"] == questions[1]], \
        "第 11 块不加 Q1 记录"
    s0 = [r for r in prefixed if r["state"]["loc"] == "取经路"
          and r["state"]["time_step"] == 0]
    assert len(s0) == 3
    assert {r["question"] for r in s0} == {questions[0], questions[2],
                                           questions[3]}
    fail = [r for r in prefixed
            if r["state"]["loc"] in ("水帘洞", "天宫", "南海")]
    assert len(fail) == 3
    assert all(r["memory_prefix"].count("\n") == 3 for r in fail)
    assert all(r["question"] == questions[0] for r in fail)


def test_chunk12_probe_state_format():
    """第 12 块：48 条，原设计答案区是正确答案的两遍（答后稳住，形式与第 11 块
    相同）；第 13 块退役双句（单双监督冲突，见 docs/CHUNK13_DIAGNOSIS.md），
    现为单句。内容是探针态直击：A1 裸 Q0 精确态 7 条（7 地 × 第 2 步、
    随身 []）、A2 寄存器 Q0 精确态 7 条（同态、register_line 前置）、
    A3 Q3 昼夜边界对 14 条（step 3 白天 + step 4 夜晚）、A4 Q3 昼夜
    边界对 14 条（step 7 夜晚 + step 8 白天）、A5 Q3 探针精确态 1 条
    （取经路 step 2 白天随身 []）、B 组记忆前缀 5 条（天宫 Q0 ×2、
    取经路 Q3 ×2、S0 Q3 ×1）；Q1 0 条（探针 Q1 是 16 token 预算问题，
    环 Q1 已 3/3）。记忆前缀行仍用单遍答案（与环缓存一致）。恰 1 条与
    chunk11 文本相同（流沙河 Q0 裸 step 2，第 11 块轮转随身恰好撞上 []）。"""
    recs = _chunk12_records()
    assert len(recs) == 48
    questions = ["你在什么地方。", "在场人物有谁。",
                 "随身物品有什么。", "现在是白天还是夜晚。"]
    locs = ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]
    for r in recs:
        ans = r["answer"]
        assert ans.count("。") == 1, f"答案区应恰为单句（第 13 块退役双句）：{r['text'][:80]!r}"
        assert r["text"][r["answer_start"]:] == ans
        assert r["state"]["carried"] == [], \
            f"第 12 块全部随身 []（探针态）：{r['text'][:80]!r}"
        prefix = r["memory_prefix"]
        if prefix:
            assert r["text"].startswith(prefix)
            assert prefix.endswith("\n")
            for line in prefix.rstrip("\n").split("\n"):
                assert any(line.startswith(q) for q in questions)
                assert line.endswith("。")
                assert len(line) <= 64
                # 前缀行 = 提问 + 单遍答案，共 2 个句号，不是两遍答案。
                assert line.count("。") == 2, f"前缀行不应含两遍答案：{line!r}"
    bare = [r for r in recs if not r["memory_prefix"]]
    prefixed = [r for r in recs if r["memory_prefix"]]
    assert len(bare) == 43 and len(prefixed) == 5
    # A1：裸 Q0 精确态 7 条（7 地 × step 2，随身 []）。
    a1 = [r for r in bare if "register_line" not in r
          and r["question"] == questions[0]]
    assert len(a1) == 7
    assert {r["state"]["loc"] for r in a1} == set(locs)
    assert all(r["state"]["time_step"] == 2 for r in a1)
    # A2：寄存器 Q0 精确态 7 条（同态，register_line 前置）。
    a2 = [r for r in bare if "register_line" in r]
    assert len(a2) == 7
    assert {r["state"]["loc"] for r in a2} == set(locs)
    assert all(r["state"]["time_step"] == 2 for r in a2)
    assert all(r["question"] == questions[0] for r in a2)
    assert all(r["text"].startswith(r["register_line"] + "\n") for r in a2)
    assert all(r["register_line"] == f"你在{r['state']['loc']}。"
               for r in a2)
    # A3/A4：Q3 边界对各 14 条（step 3/4 与 step 7/8）。
    a3 = [r for r in bare if r["question"] == questions[3]
          and r["state"]["time_step"] in (3, 4)]
    a4 = [r for r in bare if r["question"] == questions[3]
          and r["state"]["time_step"] in (7, 8)]
    assert len(a3) == 14 and len(a4) == 14
    assert len([r for r in a3 if "白天" in r["answer"]]) == 7
    assert len([r for r in a3 if "夜晚" in r["answer"]]) == 7
    assert len([r for r in a4 if "白天" in r["answer"]]) == 7
    assert len([r for r in a4 if "夜晚" in r["answer"]]) == 7
    # A5：Q3 探针精确态 1 条（取经路 step 2 白天随身 []）。
    a5 = [r for r in bare if r["question"] == questions[3]
          and r["state"]["time_step"] == 2]
    assert len(a5) == 1
    assert a5[0]["state"] == {"loc": "取经路", "time_step": 2, "carried": []}
    assert a5[0]["answer"] == "现在是白天。"
    # B 组 5 条：天宫 Q0 ×2、取经路 Q3 ×2、S0 Q3 ×1。
    tg = [r for r in prefixed if r["state"]["loc"] == "天宫"]
    assert len(tg) == 2
    assert all(r["question"] == questions[0] for r in tg)
    assert {r["state"]["time_step"] for r in tg} == {2, 5}
    assert all(r["memory_prefix"].count("\n") == 3 for r in tg)
    q3pre = [r for r in prefixed if r["state"]["loc"] == "取经路"
             and r["state"]["time_step"] == 2]
    assert len(q3pre) == 2
    assert all(r["question"] == questions[3] for r in q3pre)
    assert {r["memory_prefix"].count("\n") for r in q3pre} == {2, 3}
    s0 = [r for r in prefixed if r["state"]["loc"] == "取经路"
          and r["state"]["time_step"] == 0]
    assert len(s0) == 1
    assert s0[0]["question"] == questions[3]
    assert s0[0]["memory_prefix"].count("\n") == 2
    assert not [r for r in recs if r["question"] == questions[1]], \
        "第 12 块不加 Q1 记录"
    # 恰 1 条与 chunk11 文本相同（流沙河 Q0 裸 step 2）。
    c11 = {json.loads(l)["text"] for l in
           (Path(__file__).resolve().parent.parent
            / "data" / "processed" / "chunk11_drills.jsonl").read_text(
                encoding="utf-8").splitlines() if l.strip()}
    overlap = [r for r in recs if r["text"] in c11]
    assert len(overlap) == 1, f"与 chunk11 重叠应恰为 1 条，实得 {len(overlap)}"
    assert overlap[0]["state"] == {"loc": "流沙河", "time_step": 2,
                                   "carried": []}
    assert overlap[0]["question"] == questions[0]


def _chunk13_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk13_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def test_chunk13_cleanup_format():
    """第 13 块：清理包 3 条（第 12 块仅有的 3 条全新提示记录，单句版：
    天宫 Q0 记忆前缀第 2/5 步、取经路 Q3 记忆前缀第 2 步；底座 s3600）。
    全库按完整提示键无冲突（第 13 块退役双句、清零约 70 个单双监督冲突；
    见 docs/CHUNK13_DIAGNOSIS.md）。"""
    assert "chunk13_drills.jsonl" in WORLD_RECORD_FILES
    recs = _chunk13_records()
    assert len(recs) == 3
    for r in recs:
        assert r["answer"].count("。") == 1, f"第 13 块答案应为单句：{r['text'][:80]!r}"
    assert {(r["state"]["loc"], r["state"]["time_step"], r["question"])
            for r in recs} == {
        ("天宫", 2, "你在什么地方。"), ("天宫", 5, "你在什么地方。"),
        ("取经路", 2, "现在是白天还是夜晚。")}
    # 全库（清理后）按完整提示键无冲突：同一提示只对应一种答案。
    proc = Path(__file__).resolve().parent.parent / "data" / "processed"
    bykey = {}
    for name in WORLD_RECORD_FILES:
        for line in (proc / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "answer_start" not in r:
                continue
            # answer_start=0 的记录（全序列 loss）没有具体的提示键，跳过冲突检查
            if r["answer_start"] == 0:
                continue
            key = r["text"][:r["answer_start"]]
            if key in bykey:
                assert bykey[key] == r["answer"], f"冲突提示：{key[:80]!r}"
            bykey[key] = r["answer"]


def _chunk14_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk14_drills.jsonl").read_text(
                     encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def test_chunk14_q2_carried_format():
    """第 14 块：Q2 随身 16 条（裸最小对 4 + 环缓存态 4 + 他地对比 6 +
    多件随身 2；6 新 + 10 加权；空 7 非空 9；单句版；底座 s3900）。
    全库按完整提示键无冲突（含坍缩后的 read_drills 25 条 Q2 单句；
    见 docs/CHUNK14_DESIGN.md）。"""
    assert "chunk14_drills.jsonl" in WORLD_RECORD_FILES
    recs = _chunk14_records()
    assert len(recs) == 16
    for r in recs:
        assert r["question"] == "随身物品有什么。", f"第 14 块应全为 Q2：{r['text'][:80]!r}"
        assert r["answer"].count("。") == 1, f"第 14 块答案应为单句：{r['text'][:80]!r}"
    assert sum(1 for r in recs if r["answer"] == "随身物品无。") == 7
    # 全库按完整提示键无冲突：同一提示只对应一种答案。
    proc = Path(__file__).resolve().parent.parent / "data" / "processed"
    bykey = {}
    for name in WORLD_RECORD_FILES:
        for line in (proc / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "answer_start" not in r:
                continue
            # answer_start=0 的记录（全序列 loss）没有具体的提示键，跳过冲突检查
            if r["answer_start"] == 0:
                continue
            key = r["text"][:r["answer_start"]]
            if key in bykey:
                assert bykey[key] == r["answer"], f"冲突提示：{key[:80]!r}"
            bykey[key] = r["answer"]

def _chunk15_records():
    recs = []
    for line in (Path(__file__).resolve().parent.parent
                 / "data" / "processed" / "chunk15_gated_drills.jsonl").read_text(
                      encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def test_chunk15_gated_format():
    """第 15 块：门控域标签 116 条（reasoning 56 + world 56 + control 4）。
    结构：
    - reasoning QA: 56 条（7 地 × 4 题 × 2 步数），标签 <reasoning>
    - world 工具: 56 条（7 地 × 4 工具 × 2 步数），标签 <world>
    - control: 4 条（经典/代码/对话/常识），标签 <reasoning>
    所有记录带显式域标签 <reasoning>/<world>，BOS 后插入，
    answer_start 正确指向答案区（域标签在 prompt 中，不计 loss）。
    全库按完整提示键无冲突。"""
    assert "chunk15_gated_drills.jsonl" in WORLD_RECORD_FILES
    recs = _chunk15_records()
    assert len(recs) == 116
    # 域分布
    by_domain = {}
    for r in recs:
        d = r.get("domain", "unknown")
        by_domain[d] = by_domain.get(d, 0) + 1
    assert by_domain.get("reasoning", 0) == 56
    assert by_domain.get("world", 0) == 56
    assert by_domain.get("经典", 0) == 1
    assert by_domain.get("代码", 0) == 1
    assert by_domain.get("对话", 0) == 1
    assert by_domain.get("常识", 0) == 1
    # 域标签检查
    for r in recs:
        text = r["text"]
        if r.get("domain") in ("reasoning", "经典", "代码", "对话", "常识"):
            assert text.startswith("<reasoning>\n"), f"推理域应以 <reasoning> 开头: {text[:50]!r}"
        elif r.get("domain") == "world":
            assert text.startswith("<world>\n"), f"世界域应以 <world> 开头: {text[:50]!r}"
    # answer_start 正确性
    for r in recs:
        assert r["text"][r["answer_start"]:] == r["answer"]
    # 全库无冲突
    proc = Path(__file__).resolve().parent.parent / "data" / "processed"
    bykey = {}
    for name in WORLD_RECORD_FILES:
        for line in (proc / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "answer_start" not in r:
                continue
            # answer_start=0 的记录（全序列 loss）没有具体的提示键，跳过冲突检查
            if r["answer_start"] == 0:
                continue
            key = r["text"][:r["answer_start"]]
            if key in bykey:
                assert bykey[key] == r["answer"], f"冲突提示：{key[:80]!r}"
            bykey[key] = r["answer"]
