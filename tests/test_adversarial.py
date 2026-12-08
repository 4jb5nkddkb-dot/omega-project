#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对抗式评测测试（evaluation/adversarial.py + Sidecar 变体路径）。

两个替身模型，同一套成对流程：
  - 模板模型：原题照抄答案、变体照抄同一答案 -> 对抗计分下得 0 分
    （s4500 的 Q3 模板坍缩就是这种模型）；
  - 真读字段的替身：按提示里的状态摘要现算答案 -> 全对。
变体必须只改一个字段、提示沿用 world_prompt（不手写文本）、
原状态不动；传统分数口径（evaluation.scoring.score）不改。
不依赖检查点，可独立运行。
"""
import json
import re
from contextlib import contextmanager
from pathlib import Path

import pytest

from evaluation.adversarial import (
    make_variant, run_pair, score_pair, summarize_pairs,
)
from evaluation.scoring import QUESTIONS, score
from evaluation.sidecar import Sidecar
from evaluation.world_state import WorldState, world_prompt
from tokenizer import CharTokenizer

ROOT = Path(__file__).resolve().parent.parent


def _tok():
    vocab = json.loads((ROOT / "data" / "processed"
                        / "generalist_vocab.json").read_text())
    return CharTokenizer(vocab["chars"])


def _s0():
    """取经路、step 0、白天、随身空（环冻结状态 S0）。"""
    return WorldState()


def _correct_reply(state, qi):
    """按状态现算的正确答案（真读字段的替身用的就是这个逻辑）。"""
    if qi == 0:
        return f"你在{state.visitor_location}。"
    if qi == 1:
        return "在场人物" + "、".join(state.present_characters()) + "。"
    if qi == 2:
        carried = state.carried_items()
        return "随身物品" + ("、".join(carried) if carried else "无") + "。"
    return f"现在是{state.day_night()}。"


# ---------------------------------------------------------------------------
# 变体构造：只改一个字段
# ---------------------------------------------------------------------------

def test_variant_q0_changes_location_only():
    st = _s0()
    var, desc = make_variant(st, 0)
    assert var.visitor_location == "南海"  # 轮换表下一个
    assert st.visitor_location == "取经路"  # 原状态不动
    assert "取经路->南海" in desc
    assert score(st, 0, "你在取经路。")[0] is True
    assert score(var, 0, "你在取经路。")[0] is False  # 原答案在变体上错
    assert score(var, 0, "你在南海。")[0] is True


def test_variant_q1_changes_character_set():
    st = _s0()
    var, desc = make_variant(st, 1)
    assert var.visitor_location == "南海"
    assert "观音" in var.present_characters()
    assert "观音" not in st.present_characters()
    orig_reply = "在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。"
    assert score(st, 1, orig_reply)[0] is True
    assert score(var, 1, orig_reply)[0] is False  # 变体缺观音
    assert score(var, 1, _correct_reply(var, 1))[0] is True
    # 从南海出发，变体回取经路（去掉观音）。
    var2, _ = make_variant(var, 1)
    assert var2.visitor_location == "取经路"
    assert "观音" not in var2.present_characters()


def test_variant_q2_toggles_carried_visible_unchanged():
    st = _s0()
    assert st.carried_items() == []
    assert st.present_items() == ["锦襕袈裟"]
    var, desc = make_variant(st, 2)
    assert var.carried_items() == ["蟠桃"]
    assert var.present_items() == ["锦襕袈裟"]  # 可见不动
    assert score(st, 2, "随身物品无。")[0] is True
    assert score(var, 2, "随身物品无。")[0] is False
    assert score(var, 2, "随身物品蟠桃。")[0] is True
    # 非空 -> 放回原处，随身空、可见恢复。
    var2, _ = make_variant(var, 2)
    assert var2.carried_items() == []
    assert var2.present_items() == ["锦襕袈裟"]


def test_variant_q3_flips_daynight_only():
    st = _s0()
    var, desc = make_variant(st, 3)
    assert st.day_night() == "白天" and var.day_night() == "夜晚"
    assert var.time_step == st.time_step + 4
    assert var.visitor_location == st.visitor_location
    assert var.present_characters() == st.present_characters()
    assert var.present_items() == st.present_items()
    assert var.carried_items() == st.carried_items()
    assert score(st, 3, "现在是白天。")[0] is True
    assert score(var, 3, "现在是白天。")[0] is False
    assert score(var, 3, "现在是夜晚。")[0] is True


def test_variant_prompts_are_vocab_clean():
    """变体提示沿用 world_prompt 构造，只含词表内字符（无 UNK）。"""
    tok = _tok()
    st = _s0()
    for qi in range(4):
        var, _ = make_variant(st, qi)
        for s in (st, var):
            ids = tok.encode(world_prompt(s, QUESTIONS[qi]), add_bos=True)
            assert tok.UNK not in ids, f"Q{qi} 变体提示含 UNK"


def test_make_variant_rejects_bad_qi():
    with pytest.raises(ValueError):
        make_variant(_s0(), 4)


# ---------------------------------------------------------------------------
# 计分规则
# ---------------------------------------------------------------------------

def test_score_pair_truth_table():
    assert score_pair(True, True) == {"orig_ok": True, "var_ok": True,
                                      "adv_ok": True, "invalid": False}
    assert score_pair(True, False)["adv_ok"] is False
    assert score_pair(True, False)["invalid"] is True  # 原题对变体错 = 无效
    assert score_pair(False, True)["adv_ok"] is False
    assert score_pair(False, True)["invalid"] is False
    assert score_pair(False, False)["adv_ok"] is False


# ---------------------------------------------------------------------------
# 替身模型：同一套流程，模板得 0、真读字段全对
# ---------------------------------------------------------------------------

def _template_generate_fn(qi):
    """模板模型：不管提示是什么，永远照抄原题的正确答案。"""
    fixed = _correct_reply(_s0(), qi)
    return lambda prompt: fixed


def _reader_generate_fn(qi):
    """真读字段的替身：从提示的状态摘要里现算答案。"""
    def gen(prompt):
        summ = prompt.split("\n")[0]
        loc = re.search(r"你在(.+?)。", summ).group(1)
        chars = re.search(r"在场人物(.+?)。", summ).group(1)
        carried = re.search(r"随身物品(.+?)。", summ).group(1)
        dn = re.search(r"时间第.+?步(白天|夜晚)。", summ).group(1)
        if qi == 0:
            return f"你在{loc}。"
        if qi == 1:
            return f"在场人物{chars}。"
        if qi == 2:
            return f"随身物品{carried}。"
        return f"现在是{dn}。"
    return gen


def test_template_model_scores_zero_adversarial():
    """模板模型：原题全对、变体全错 -> 对抗 0 分、4 题全无效。"""
    pairs = [run_pair(_template_generate_fn(qi), _s0(), qi)
             for qi in range(4)]
    assert all(p["orig_ok"] for p in pairs)
    assert all(not p["var_ok"] for p in pairs)
    assert all(p["invalid"] for p in pairs)
    summ = summarize_pairs(pairs)
    assert summ == {"n": 4, "traditional": 4, "adversarial": 0, "invalid": 4}


def test_reader_model_scores_full_adversarial():
    """真读字段的替身：原题 + 变体全对 -> 对抗满分。"""
    pairs = [run_pair(_reader_generate_fn(qi), _s0(), qi)
             for qi in range(4)]
    assert all(p["adv_ok"] for p in pairs)
    assert all(not p["invalid"] for p in pairs)
    summ = summarize_pairs(pairs)
    assert summ == {"n": 4, "traditional": 4, "adversarial": 4, "invalid": 0}


def test_run_pair_keeps_traditional_score_visible():
    """成对结果同时保留传统分（原题）与对抗分，不改旧口径。"""
    res = run_pair(_template_generate_fn(2), _s0(), 2)
    assert res["orig_ok"] is True and res["adv_ok"] is False
    assert res["orig_reply"] == "随身物品无。"
    assert res["var_reply"] == "随身物品无。"
    assert "Q2" in res["variant"]


# ---------------------------------------------------------------------------
# Sidecar 变体路径：同一记忆前缀、不写记忆
# ---------------------------------------------------------------------------

class _FakeTok:
    UNK = 999

    def encode(self, text, add_bos=False):
        return [1]


@contextmanager
def _sidecar_with_stub(canned):
    """Sidecar + 桩 generate：canned(prompt) -> reply，并记录收到的提示。"""
    seen = []
    sc = Sidecar(model=None, tokenizer=_FakeTok(), state=_s0())
    orig_generate = Sidecar.generate

    def stub(self, prompt, max_new=None):
        seen.append(prompt)
        return canned(prompt)
    Sidecar.generate = stub
    try:
        yield sc, seen
    finally:
        Sidecar.generate = orig_generate


def test_sidecar_variant_scores_against_variant_and_does_not_remember():
    st = _s0()
    var, _ = make_variant(st, 2)
    with _sidecar_with_stub(lambda p: "随身物品无。") as (sc, seen):
        # 原题答对会写记忆；变体那一问按变体判分（错），且不写记忆。
        reply, err, _ = sc.ask_question(2)
        assert err == 0.0 and len(sc.memory) == 1
        vreply, verr, _ = sc.ask_question(2, variant_state=var)
        assert verr == 1.0  # "随身物品无。"在变体（带蟠桃）上错
        assert len(sc.memory) == 1  # 变体回复没进缓存
        # 变体提示里是变体摘要，不是原摘要。
        assert "随身物品蟠桃" in seen[-1]
        assert "你在取经路" in seen[-1]


def test_sidecar_variant_reuses_pre_step_memory_prefix():
    """变体那一问：记忆前缀按原状态（本步之前），提示按变体状态。

    注意：这里打桩打在模块级 generate 上（不是 Sidecar.generate），
    这样真的 Sidecar.generate 会跑、把记忆前缀拼进提示；桩只负责
    返回固定回复。FakeTok.encode 会记下它编过的完整提示文本。
    """
    import evaluation.sidecar as sidecar_mod

    encoded = []

    class _RecordingTok(_FakeTok):
        def encode(self, text, add_bos=False):
            encoded.append(text)
            return [1]

    st = _s0()
    sc = Sidecar(model=None, tokenizer=_RecordingTok(), state=st)
    sc.memory.add_success(st.summary(), QUESTIONS[1],
                          "在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。")
    var, _ = make_variant(st, 1)  # 变体去南海
    real_generate = sidecar_mod.generate
    sidecar_mod.generate = (lambda model, tok, ids, max_new_tokens=None,
                            temperature=0.0, device=None:
                            "在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。")
    try:
        sc.ask_question(1, variant_state=var)
    finally:
        sidecar_mod.generate = real_generate
    prompt = encoded[-1]
    # 同一记忆前缀（原状态的答对行）在前，变体摘要在后。
    assert prompt.startswith("在场人物有谁。在场人物孙悟空、唐僧、猪八戒、沙僧、白龙马。\n")
    assert "你在南海" in prompt
    assert len(sc.memory) == 1  # 跑变体不改记忆


def test_memory_snapshot_restore_roundtrip():
    st = _s0()
    sc = Sidecar(model=None, tokenizer=_FakeTok(), state=st)
    sc.memory.add_success(st.summary(), QUESTIONS[0], "你在取经路。")
    snap = sc.memory.snapshot()
    sc.memory.add_success(st.summary(), QUESTIONS[1], "在场人物孙悟空。")
    assert len(sc.memory) == 2
    sc.memory.restore(snap)
    assert len(sc.memory) == 1
    assert sc.memory.examples()[0]["reply"] == "你在取经路。"
