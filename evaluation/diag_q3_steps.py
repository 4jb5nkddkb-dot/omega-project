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
    if args.out:
        print(f"rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
