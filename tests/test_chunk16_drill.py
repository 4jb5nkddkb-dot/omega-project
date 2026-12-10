"""第 16 块钻取稀释修法测试（稀释修法简报 §1–§3）。

测四件事（沿用 test_dataset.py / test_answer_mask.py 的套路）：
1. chunk16_drills.jsonl：12 条 Q3 最小对比对（补缺格），7 地各有一组
   完整的 (3 白天, 4 夜晚) 对；答案区只差昼夜词；全库按完整提示键
   无冲突；不与已有记录逐字重复。
2. drill_stream(tok)：151 条记录（139 条第 15 块 + 12 条第 16 块），
   掩码与 token 数对齐，每条答案 span 的 token 在掩码里全为 True。
3. make_batch_fn(drill=...)：每批钻取行恰好 1 行（合成语料上数得
   出来）；钻取窗口必含完整答案区，且 loss_mask 只留答案区 token。
4. 接 drill 后每批仍是 2 行世界域、门 6 左 / 2 右（v3 配比不动）。
"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tokenizer import CharTokenizer
from training.dataset import (
    CHUNK16_DRILL_FILES,
    WORLD_RECORD_FILES,
    _anchored_start,
    _drill_row,
    domain_texts,
    drill_stream,
    make_batch_fn,
)

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
QUESTIONS = ["你在什么地方。", "在场人物有谁。",
             "随身物品有什么。", "现在是白天还是夜晚。"]
LOCS = ["花果山", "水帘洞", "高老庄", "流沙河", "取经路", "南海", "天宫"]


def _tok():
    vocab = json.loads((PROC / "generalist_vocab.json").read_text())
    return CharTokenizer(vocab["chars"])


def _read_jsonl(name):
    recs = []
    for line in (PROC / name).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            assert rec["text"][rec["answer_start"]:] == rec["answer"]
            recs.append(rec)
    return recs


def _chunk16_records():
    return _read_jsonl("chunk16_drills.jsonl")


@pytest.fixture(scope="module")
def real_corpus():
    tok = _tok()
    ids, masks = domain_texts(tok, return_answer_masks=True)
    drill = drill_stream(tok)
    return ids, masks, drill


def test_chunk16_q3_pairs_format():
    """第 16 块：Q3 最小对比对 12 条（补缺格），7 地各有一组完整的
    (3 白天, 4 夜晚) 对；答案区只差昼夜词；全库按完整提示键无冲突；
    不与已有记录逐字重复（第 12 块 A3 已有裸随身 [] 的 3/4 对，本组
    随身固定金箍棒，见 build_chunk16_drills.py）。"""
    assert "chunk16_drills.jsonl" in WORLD_RECORD_FILES
    recs = _chunk16_records()
    assert len(recs) == 12
    for r in recs:
        assert r["question"] == QUESTIONS[3]
        assert r["answer"].count("。") == 1, "答案应为单句"
        assert r["memory_prefix"] == "", "第 16 块 Q3 对应为裸格式"
        assert r["state"]["carried"] == ["金箍棒"]
    # 7 地各有一组完整的 (3 白天, 4 夜晚) 对：新补的格 + 库里已有的
    # 配对格；同地点两条除时间词与答案昼夜词外逐字相同。
    # 全库 Q3（随身金箍棒）格：(地点, 步数) -> 是否存在。
    grid = set()
    for name in WORLD_RECORD_FILES:
        for line in (PROC / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("question") != QUESTIONS[3]:
                continue
            if list(r.get("state", {}).get("carried", [])) != ["金箍棒"]:
                continue
            grid.add((r["state"]["loc"], r["state"]["time_step"]))
    for loc in LOCS:
        assert (loc, 3) in grid and (loc, 4) in grid, \
            f"{loc} 应有一组完整的 3/4 对（随身金箍棒）"
    for r in recs:
        assert r["answer"] == ("现在是白天。"
                               if r["state"]["time_step"] == 3
                               else "现在是夜晚。")
    # 本组 12 条是补缺格（每条的配对格或在库里已有、或同在本文件里；
    # 不重复的断言在 build_chunk16_drills.py 的 verify() 里）。
    # 全库按完整提示键无冲突：同一提示只对应一种答案。
    bykey = {}
    for name in WORLD_RECORD_FILES:
        for line in (PROC / name).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "answer_start" not in r or r["answer_start"] == 0:
                continue
            key = r["text"][:r["answer_start"]]
            if key in bykey:
                assert bykey[key] == r["answer"], f"冲突提示：{key[:80]!r}"
            bykey[key] = r["answer"]


def test_drill_stream_builds(real_corpus):
    """钻取流：151 条记录（139 条第 15 块 + 12 条第 16 块），掩码与
    token 数对齐，每条答案 span 的 token 在掩码里全为 True，span
    不越界（字符级分词器一字一 token，字符下标即 token 下标）。"""
    ids, masks, drill = real_corpus
    drill_ids, drill_mask, spans = drill
    assert set(CHUNK16_DRILL_FILES) == {
        "chunk15_gated_drills.jsonl",
        "chunk15_h1_drills.jsonl",
        "chunk16_drills.jsonl",
    }
    assert len(spans) == 151, f"钻取流应为 151 条，实得 {len(spans)}"
    assert len(drill_ids) == len(drill_mask)
    assert len(drill_ids) > 1000, "钻取流过短（应约 18k token）"
    for a, b in spans:
        assert 0 <= a < b <= len(drill_ids), (a, b)
        assert bool(drill_mask[a:b].all()), \
            f"答案 span [{a}, {b}) 在掩码里不全为 True"
        assert 1 <= b - a <= 64, f"答案 span 长度异常：{b - a}"
    # 钻取流答案区占比应与 151 条记录的答案区占比一致（约 8–15%）。
    frac = float(drill_mask.float().mean())
    assert 0.05 < frac < 0.20, f"drill answer fraction {frac:.3f}"
    # 钻取流是世界域的子集：答案区占比高于世界大流（大流含无答案区
    # 的旧记录，掩码全 True 段多）。
    assert float(masks["世界"].float().mean()) > frac


def test_drill_row_anchored_on_real_spans(real_corpus):
    """答案锚定采样（真实 span）：200 次抽钻取行，窗口必含完整答案区，
    且 loss_mask 只留答案区 token（至多差首个 token——窗口起点恰好
    落在答案起点时，首个答案 token 在输入侧而不在目标侧）。"""
    _, _, drill = real_corpus
    drill_ids, drill_mask, spans = drill
    rng = np.random.default_rng(0)
    for _ in range(200):
        s, x, y, lm = _drill_row(rng, drill, seq_len=128)
        assert x.shape == (128,) and y.shape == (128,)
        assert lm.shape == (128,) and lm.dtype == torch.bool
        # 窗口必含一条完整答案 span。
        hit = [(a, b) for a, b in spans if s <= a and b <= s + 128]
        assert len(hit) >= 1, f"窗口起点 {s} 未含完整答案区"
        # 每条落入窗口的答案 span，其目标侧 token 全计 loss
        # （除窗口起点恰落答案起点时首个 token 在输入侧）。
        # 注意：128 窗口里可能落入相邻记录的答案区（钻取流记录短），
        # 故不断言 True 总数等于某一条 span 长，只断言每条 span
        # 的目标侧 token 全为 True。
        for a, b in hit:
            lo = max(0, a - s - 1)
            hi = b - s - 1
            assert 0 <= lo < hi <= 128, (a, b, s)
            assert bool(lm[lo:hi].all()), \
                f"答案 span [{a}, {b}) 在目标侧掩码里不全为 True"
            assert (b - a) - 1 <= (hi - lo) <= (b - a)
        # 窗口内至少含一条完整答案的 loss（不止一个 token）。
        assert int(lm.sum()) >= 1
        # targets 是 inputs 右移一位（同一窗口内）。
        assert torch.equal(y[:-1], x[1:])
        # _anchored_start 的区间本身：起点不超出合法范围。
        assert 0 <= s <= len(drill_ids) - 128 - 2


def test_anchored_start_edges():
    """_anchored_start 边界：答案在流首尾、答案贴窗边时仍合法。"""
    rng = np.random.default_rng(0)
    # 答案在流首：起点只能是 0。
    assert _anchored_start(rng, 0, 10, 500, 128) == 0
    # 答案在流尾：起点夹到 ans_end - seq_len。
    s = _anchored_start(rng, 200, 210, 300, 128)
    assert 72 <= s <= 200 and s + 128 >= 210
    # 答案比窗口长：退回答案起点附近，不崩。
    s = _anchored_start(rng, 100, 300, 1000, 128)
    assert 0 <= s <= 1000 - 128 - 2


def _synthetic():
    """合成小语料：各域 token 值互不重叠，钻取行可凭 token 值认出。
    世界域用 arange（大流窗口严格递增、值 ≥1000）；钻取流用
    arange（窗口严格递增、值 <300）；其余域为常数行。"""
    seq_len = 16
    ids = {
        "经典": torch.full((500,), 11, dtype=torch.long),
        "代码": torch.full((500,), 22, dtype=torch.long),
        "对话": torch.full((500,), 33, dtype=torch.long),
        "常识": torch.full((500,), 44, dtype=torch.long),
        "推理": torch.full((500,), 55, dtype=torch.long),
        "世界": torch.arange(1000, 3000, dtype=torch.long),
    }
    masks = {"世界": torch.zeros(2000, dtype=torch.bool)}
    drill_ids = torch.arange(300, dtype=torch.long)
    drill_mask = torch.zeros(300, dtype=torch.bool)
    spans = [(50, 60), (150, 160), (250, 260)]
    for a, b in spans:
        drill_mask[a:b] = True
    drill = (drill_ids, drill_mask, spans)
    return ids, masks, drill, seq_len, spans


def _is_drill_row(row):
    """钻取行：严格递增（arange 窗口）且值 <300。"""
    v = row.tolist()
    return all(v[i + 1] == v[i] + 1 for i in range(len(v) - 1)) \
        and v[-1] < 300


def _is_big_world_row(row):
    """大流世界行：严格递增且值 ≥1000。"""
    v = row.tolist()
    return all(v[i + 1] == v[i] + 1 for i in range(len(v) - 1)) \
        and v[0] >= 1000


def test_batch_has_exactly_one_drill_row():
    """每批钻取行恰好 1 行：合成语料上跑 50 批，每批恰好 1 行来自
    钻取流（其余世界行仍走大流）。"""
    ids, masks, drill, seq_len, _ = _synthetic()
    batch_fn = make_batch_fn(ids, seq_len=seq_len, batch_size=8, seed=7,
                             answer_masks=masks, drill=drill)
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y, gt, lm = batch_fn(rng)
        assert x.shape == (8, seq_len)
        drill_rows = [i for i in range(8) if _is_drill_row(x[i])]
        assert len(drill_rows) == 1, \
            f"每批应恰好 1 行钻取行，实得 {len(drill_rows)}"
        big_rows = [i for i in range(8) if _is_big_world_row(x[i])]
        assert len(big_rows) == 1, "每批应恰好 1 行大流世界行"
        # 门目标：钻取行与大流世界行同为世界域 0.0；全批 6 左 / 2 右。
        assert int((gt[:, 0] == 1.0).sum()) == 6
        assert int((gt[:, 0] == 0.0).sum()) == 2
        assert float(gt[drill_rows[0], 0]) == 0.0
        assert float(gt[big_rows[0], 0]) == 0.0


def test_drill_window_contains_full_answer_and_answer_only_mask():
    """钻取窗口必含完整答案区，且 loss_mask 只留答案区 token：
    合成语料上跑 50 批，钻取行的窗口起点（行首 token 值即流内
    下标）必含一条完整答案 span；目标侧掩码 True 数为 span 长
    或 span 长减 1（起点恰落答案起点时首个 token 在输入侧），
    且 True 的位置连续；大流世界行掩码全 False（合成大流无答案区）。"""
    ids, masks, drill, seq_len, spans = _synthetic()
    batch_fn = make_batch_fn(ids, seq_len=seq_len, batch_size=8, seed=7,
                             answer_masks=masks, drill=drill)
    rng = np.random.default_rng(0)
    for _ in range(50):
        x, y, gt, lm = batch_fn(rng)
        di = [i for i in range(8) if _is_drill_row(x[i])][0]
        s = int(x[di, 0])
        hit = [(a, b) for a, b in spans if s <= a and b <= s + seq_len]
        assert len(hit) >= 1, f"钻取窗口起点 {s} 未含完整答案区"
        a, b = hit[0]
        n_true = int(lm[di].sum())
        assert (b - a) - 1 <= n_true <= (b - a), \
            f"钻取行掩码 True 数异常：{n_true} vs span {b - a}"
        idx = lm[di].nonzero(as_tuple=True)[0]
        assert int(idx.max()) - int(idx.min()) == len(idx) - 1
        bi = [i for i in range(8) if _is_big_world_row(x[i])][0]
        assert not bool(lm[bi].any()), "大流世界行掩码应全 False"
        assert torch.equal(y[di][:-1], x[di][1:])


def test_batch_shapes_and_gate_unchanged_with_drill(real_corpus):
    """接 drill 后每批仍是 2 行世界域、门 6 左 / 2 右（v3 配比不动），
    且 loss_mask 有 True 项（答案区 loss 在跑）。"""
    ids, masks, drill = real_corpus
    batch_fn = make_batch_fn(ids, seq_len=128, batch_size=8, seed=7,
                             answer_masks=masks, drill=drill)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x, y, gt, lm = batch_fn(rng)
        assert x.shape == y.shape == gt.shape == lm.shape == (8, 128)
        assert lm.dtype == torch.bool
        assert int((gt[:, 0] == 1.0).sum()) == 6
        assert int((gt[:, 0] == 0.0).sum()) == 2
        assert int(lm.sum()) > 0
        assert torch.equal(y[:, :-1], x[:, 1:])


def test_drill_requires_answer_masks():
    """drill 必须与 answer_masks 同给（钻取行只计答案区 loss 是配方
    的一部分）；不给掩码时明确报错，不静默跑全序列 loss。"""
    ids, masks, drill, seq_len, _ = _synthetic()
    with pytest.raises(ValueError, match="requires answer_masks"):
        make_batch_fn(ids, seq_len=seq_len, batch_size=8, seed=7,
                      drill=drill)
