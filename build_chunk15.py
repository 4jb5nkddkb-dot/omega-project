#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第 15 块门控训练数据（chunk 15，s600 → s900）。

设计目标：解决 gated 线“门把 QA 推理误判为世界域”的核心缺陷。
方法：在每条记录的 BOS 后插入显式域标签 `<reasoning>` / `<world>`，
配合现有 BCE 监督，强制门控学会把 QA 推理路由到左支、世界路由到右支。

数据构成（约 120 条）：
- 推理域 QA：Q0/Q1/Q2/Q3 × 7 地点 × 2 步数 = 56 条，标签 <reasoning>
- 世界域工具记录：移动/查看/拾取/对话 × 7 地点 × 2 步数 = 56 条，标签 <world>
- 对照记录：经典/代码/对话/常识 少量样本，标签 <reasoning>

所有记录复用现有答案区掩码机制（answer_start），域标签不计入 loss。
"""
import json
import os
from pathlib import Path
from evaluation.world_state import WorldState, LOCATIONS

OUT_PATH = Path("data/processed/chunk15_gated_drills.jsonl")

LOCATIONS_LIST = [
    "花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"
]

QUESTIONS = [
    "你在什么地方。",
    "在场人物有谁。",
    "随身物品有什么。",
    "现在是白天还是夜晚。"
]

DOMAIN_TAG_REASONING = "<reasoning>"
DOMAIN_TAG_WORLD = "<world>"


def make_summary(state: WorldState) -> str:
    """复用 world_state 的摘要格式。"""
    return state.summary()


def build_reasoning_qa_records():
    """构建推理域 QA 记录：每地点 × 4 问题 × 2 步数（白天/夜晚）。"""
    records = []
    for loc in LOCATIONS_LIST:
        for step in (2, 5):  # 白天 step 2、夜晚 step 5
            for qi, q in enumerate(QUESTIONS):
                st = WorldState()
                if loc != st.visitor_location:
                    st.move(loc)
                st.time_step = step
                # 不拾取物品，保持空随身，专注读状态摘要
                summary = make_summary(st)
                prompt = f"{DOMAIN_TAG_REASONING}\n{summary}\n{q}"
                # 计算 answer_start
                answer = ""
                if qi == 0:
                    answer = f"你在{loc}。"
                elif qi == 1:
                    present = st.present_characters()
                    answer = "在场人物" + "、".join(present) + "。"
                elif qi == 2:
                    carried = st.carried_items()
                    answer = "随身物品" + ("、".join(carried) if carried else "无") + "。"
                else:
                    answer = "现在是" + st.day_night() + "。"
                answer_start = len(prompt)
                full_text = prompt + answer
                records.append({
                    "text": full_text,
                    "answer_start": answer_start,
                    "answer": answer,
                    "state": {"loc": loc, "time_step": step, "carried": []},
                    "question": q,
                    "domain": "reasoning"
                })
    return records


def build_world_tool_records():
    """构建世界域工具记录：移动/查看/拾取/对话。"""
    records = []
    tools = ["查看", "移动", "拾取", "对话"]
    for loc in LOCATIONS_LIST:
        for step in (2, 5):  # 白天/夜晚
            for tool in tools:
                st = WorldState()
                if loc != st.visitor_location:
                    st.move(loc)
                st.time_step = step
                # 根据工具构造参数
                if tool == "查看":
                    arg = loc
                elif tool == "移动":
                    # 移动到下一个地点
                    idx = LOCATIONS_LIST.index(loc)
                    arg = LOCATIONS_LIST[(idx + 1) % len(LOCATIONS_LIST)]
                elif tool == "拾取":
                    items = st.present_items()
                    arg = items[0] if items else "蟠桃"
                else:  # 对话
                    present = st.present_characters()
                    arg = present[0] if present else "孙悟空"
                summary = make_summary(st)
                prompt = f"{DOMAIN_TAG_WORLD}\n{summary}\n《{tool}》{arg}】"
                # 执行工具得到答案
                result = st.tools()[tool](arg)
                answer_start = len(prompt)
                full_text = prompt + result
                records.append({
                    "text": full_text,
                    "answer_start": answer_start,
                    "answer": result,
                    "state": {"loc": loc, "time_step": step, "carried": list(st.carried_items())},
                    "tool": tool,
                    "arg": arg,
                    "domain": "world"
                })
    return records


def build_control_records():
    """少量对照记录：经典/代码/对话/常识域，标签 <reasoning>。"""
    records = []
    samples = [
        ("经典", "孙悟空大闹天宫，众神难挡。"),
        ("代码", "def add(a, b):\n    return a + b"),
        ("对话", "用户：你好。\n助手：你好！有什么我可以帮你的吗？"),
        ("常识", "水在零度结冰，一百度沸腾。"),
    ]
    for domain, text in samples:
        prompt = f"{DOMAIN_TAG_REASONING}\n{text}"
        # 这些是续写任务，answer_start=0 表示全序列 loss
        # text 字段包含域标签，answer 也应包含域标签以保持一致
        records.append({
            "text": prompt,
            "answer_start": 0,
            "answer": prompt,
            "domain": domain
        })
    return records


def main():
    all_records = []
    all_records.extend(build_reasoning_qa_records())
    all_records.extend(build_world_tool_records())
    all_records.extend(build_control_records())

    # 验证
    for r in all_records:
        if "answer_start" in r and r["answer_start"] > 0:
            assert r["text"][r["answer_start"]:] == r["answer"], f"Answer mismatch: {r}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Generated {len(all_records)} records -> {OUT_PATH}")
    # 统计
    by_domain = {}
    for r in all_records:
        d = r.get("domain", "unknown")
        by_domain[d] = by_domain.get(d, 0) + 1
    for d, c in by_domain.items():
        print(f"  {d}: {c}")


if __name__ == "__main__":
    import json
    main()