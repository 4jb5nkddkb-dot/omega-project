#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""对抗式评测：原题 + 单字段变体，只有真读字段才能全对。

背景（s4500 诊断，见 docs/CHUNK15_DIAGNOSIS_S4500.md）：
  - Q3 模板坍缩：32 条诊断只有 2 串逐字相同的回答，跟昼夜无关——
    现有评测会被固定模板通过；
  - H1 首句读槽失败：Q2 两次照抄可见槽、Q0 两次默认花果山——
    现有评测会被统计捷径（高频答案）通过。
对抗规则：每题在状态层只改一个字段自动生成变体；
  原题对 + 变体对 = 通过；原题对 + 变体错 = 无效（记 0 分）；
  原题错 = 0 分。变体提示一律沿用现有 world_prompt / 状态摘要构造，
  不手写文本；传统分数口径不动，同时输出传统分与对抗分。

变体规则（每题型改一个状态字段，其余不动）：
  Q0：visitor_location -> 轮换表下一个地点（在场人物/可见物品随地点变，
      这是地点字段的派生；答案变为新地点）。
  Q1：在场人物集 -> 改地点到南海（+观音）或从南海改回取经路（-观音）；
      其余地点人物集相同，变体无意义。
  Q2：随身物品 -> 空与一件互换：空时带一件不在此地的物品，非空时放回
      原处；可见物品不动（被换的物品取自非此地）。
  Q3：昼夜 -> time_step += 4（翻 (step//4)%2 奇偶，地点/人物/物品不动；
      摘要里的时间步数随之变，这是时钟字段本身）。

用法（无状态评测）：
  from evaluation.adversarial import make_variant, run_pair
  var_state, desc = make_variant(state, qi)
  res = run_pair(generate_fn, state, qi)  # generate_fn(prompt) -> reply
环评测：见 evaluation/loop.py --adversarial（同一记忆前缀、只改当前
状态字段，12 步结构不动）；Sidecar.ask_question(qi, variant_state=...)
只跑变体那一问，不写记忆。
"""
from __future__ import annotations

import copy

from .scoring import LOCATIONS_LIST, QUESTIONS, score
from .world_state import CARRIED, ITEMS, PARTY, WorldState, world_prompt

__all__ = ["make_variant", "score_pair", "run_pair", "summarize_pairs",
           "VARIANT_RULES"]

VARIANT_RULES = {
    0: "Q0：地点 -> 轮换表下一个地点",
    1: "Q1：地点 -> 南海（+观音）或从南海回取经路（-观音）",
    2: "Q2：随身物品 -> 空与一件互换（被换物品取自非此地，可见不动）",
    3: "Q3：昼夜 -> time_step += 4（翻奇偶，其余不动）",
}


def _copy_state(state: WorldState) -> WorldState:
    """复制一个 WorldState（只改副本，不动原状态）。"""
    new = copy.copy(state)
    new.char_loc = dict(state.char_loc)
    new.item_loc = dict(state.item_loc)
    new.trace = list(state.trace)
    return new


def make_variant(state: WorldState, qi: int):
    """只改一个字段生成变体状态。返回 (variant_state, description)。

    变体仍是真实 WorldState，提示用 world_prompt 照常构造；
    正确答案由 evaluation.scoring.score 对变体状态判定。
    """
    if qi not in (0, 1, 2, 3):
        raise ValueError(f"unknown question {qi}")
    var = _copy_state(state)
    if qi == 0:
        cur = state.visitor_location
        nxt = LOCATIONS_LIST[(LOCATIONS_LIST.index(cur) + 1)
                             % len(LOCATIONS_LIST)]
        var.visitor_location = nxt
        # 队伍跟随游人：在场人物/可见物品随新地点派生（与 tools()["移动"] 一致；
        # 只动队伍，观音不动）。
        for name in PARTY:
            if var.char_loc[name] == cur:
                var.char_loc[name] = nxt
        return var, f"Q0：{cur}->{nxt}"
    if qi == 1:
        cur = state.visitor_location
        nxt = "取经路" if cur == "南海" else "南海"
        var.visitor_location = nxt
        for name in PARTY:
            if var.char_loc[name] == cur:
                var.char_loc[name] = nxt
        return var, f"Q1：{cur}->{nxt}（在场人物集改变）"
    if qi == 2:
        carried = state.carried_items()
        if not carried:
            # 空 -> 带一件不在此地的物品（可见物品不动）。
            item = next(i for i in ITEMS if ITEMS[i] != state.visitor_location)
            var.item_loc[item] = CARRIED
            return var, f"Q2：随身 无->[{item}]（可见不动）"
        # 非空 -> 全部放回各自原处。
        for item in carried:
            var.item_loc[item] = ITEMS[item]
        return var, f"Q2：随身 {carried}->无（放回原处）"
    # qi == 3：只翻昼夜奇偶。
    var.time_step = state.time_step + 4
    return var, (f"Q3：{state.day_night()}->{var.day_night()}"
                 f"（step {state.time_step}->{var.time_step}）")


def score_pair(orig_ok: bool, var_ok: bool) -> dict:
    """对抗计分：原题对 + 变体对才通过；原题对 + 变体错 = 无效（0 分）。"""
    orig_ok, var_ok = bool(orig_ok), bool(var_ok)
    return {
        "orig_ok": orig_ok,
        "var_ok": var_ok,
        "adv_ok": orig_ok and var_ok,
        "invalid": orig_ok and not var_ok,
    }


def run_pair(generate_fn, state: WorldState, qi: int, max_new: int = None) -> dict:
    """原题 + 变体各跑一次。generate_fn(prompt) -> reply。

    generate_fn 由调用方提供（模型生成或替身）；本函数只负责成对
    跑分与计分，不碰模型。max_new 保留给调用方透传（本函数不用）。
    """
    var_state, desc = make_variant(state, qi)
    orig_prompt = world_prompt(state, QUESTIONS[qi])
    var_prompt = world_prompt(var_state, QUESTIONS[qi])
    orig_reply = generate_fn(orig_prompt)
    orig_ok, orig_note = score(state, qi, orig_reply)
    var_reply = generate_fn(var_prompt)
    var_ok, var_note = score(var_state, qi, var_reply)
    res = score_pair(orig_ok, var_ok)
    res.update({
        "qi": qi,
        "variant": desc,
        "orig_prompt": orig_prompt,
        "var_prompt": var_prompt,
        "orig_reply": orig_reply,
        "var_reply": var_reply,
        "orig_note": orig_note,
        "var_note": var_note,
    })
    return res


def summarize_pairs(pairs) -> dict:
    """成对结果汇总：传统分与对抗分并列，无效数单列。

    传统分 = 原题答对数（旧口径不动）；对抗分 = 两题都对数。
    """
    n = len(pairs)
    trad = sum(1 for p in pairs if p["orig_ok"])
    adv = sum(1 for p in pairs if p["adv_ok"])
    invalid = sum(1 for p in pairs if p["invalid"])
    return {"n": n, "traditional": trad, "adversarial": adv,
            "invalid": invalid}
