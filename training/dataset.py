"""通用模型（generalist）语料域与分层采样（PyTorch 版）。

域与配比（v3，2026-11-27 起，第 10 块定；2026-12-08 回调）：
    RATIOS = 经典 0.20 / 代码 0.15 / 对话 0.10 / 常识 0.15 / 推理 0.15 / 世界 0.25

数据来源（见 ~/workspace/dual_sft/GENERALIST_CORPUS.md）：
- 经典：西游记全文 + 《儒林外史》（Gutenberg #24032 繁体本经 OpenCC t2s
  转简体，均按 4622 词表整句过滤）。
- 代码：仓库 .py 文件（排除 __pycache__/archive/legacy）。
- 对话：dialogue_pilot.txt。
- 推理：现生成的中文算术/抄写/记忆格式（reasoning_text，种子固定，
  与协议记录同分布）。
- 常识：knowledge_wiki.txt（维基百科导言，CC BY-SA 4.0）+
  knowledge_youxue.txt（《幼学琼林》Gutenberg 公版），均已按词表整句过滤。
- 世界：world .jsonl 记录文件的 "text" 字段。
  明确不含：grok 包、用户粘贴的手机对话、旧检查点。

最小对（minimal-pair）记录（2026-11-20，build_minimal_pairs.py 生成，
针对性修“读可变字段并重复”：同一底本只改一个字段——地点/随身/昼夜，
答案随之变，模型若输出固定答案，7 个变体里 6 个错）：
- probe_format_records.jsonl：120 条；register_format_records.jsonl：70 条；
- carried_register_format_records.jsonl：30 条；
  daytime_register_format_records.jsonl：20 条；合计 240 条最小对记录；
  另有 character_register_format_records.jsonl（人物寄存器 150 条）与
  video_making_records.jsonl（做视频经验 52 条，2,512 字，纯文字）同属
  世界域。全部记录过词表检查（0 OOV）。

重要：语料在每次启动/断点续跑时都从磁盘文件重新构建（train_steps
--resume 会重建语料），所以启动后改语料文件会在续跑的尾段生效，
不只从下一块起生效（2026-11-14 第 13 块续跑实证）。

路径：默认用新布局（项目根目录 data/raw/ + data/processed/）；也可传
显式 paths，把训练器指向过渡期的 live 语料（~/workspace/dual_sft
+ ~/workspace/omega-chat），见 live_corpus_paths()。data/ 下文件
缺失时 get_dataloader/domain_texts 自动回落到 live 语料并打印说明。

PyTorch 化说明（与 NumPy 版 staging 文件的差别）：
- 语料加载/编码仍用 NumPy + 纯 Python（分词器是 NumPy 的，数据准备
  允许用 NumPy；合同：NumPy 只用于数据准备/分词，不用于模型）。
- domain_texts 返回 {域名: torch.LongTensor}；make_batch_fn 返回
  (inputs, targets, gate_targets) 三个 torch 张量（long/long/float）。
- 分层采样数学与 NumPy 版逐行一致：_batch_counts 最大余数法，
  每批各域条数固定，每域每批至少 1 条（batch>=6 时），域内窗口随机，
  批内顺序打乱。GeneralistDataset + StratifiedBatchSampler 把同一
  采样放进 torch DataLoader；训练器默认走 make_batch_fn（步数制，
  与 NumPy train_steps 的调用方式一致）。
"""
import glob
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

RATIOS = [("经典", 0.20), ("代码", 0.15), ("对话", 0.10),
          ("常识", 0.15), ("推理", 0.15), ("世界", 0.25)]  # v3（2026-11-27，第 10 块定；2026-12-08 回调，s4500 诊断 D3），与 configs/*.yaml 保持一致

# 门控分流（2026-11-16，用户：双半脑，门按内容动态定百分比）：
# 左支吃推理类域，右支吃世界域；门的监督目标 t=1 走左，t=0 走右。
# 世界域配比 25%（v3，2026-11-27），与 configs/*.yaml 保持一致。
# 历史注：v3 自第 10 块（2026-11-27，见 CHUNK10_DIAGNOSIS.md）起；2026-12-08 Cline 同步回 v2、用户当天接受；s4500 诊断 D3 指认世界梯度减半为环退化强嫌疑，用户 2026-12-08 决定回调 v3。
GATE_LEFT_DOMAINS = ("经典", "代码", "对话", "常识", "推理")
GATE_RIGHT_DOMAINS = ("世界",)

# 世界域 .jsonl 记录文件（按 generalist_pilot_train.py 的加载顺序）。
WORLD_RECORD_FILES = (
    "world_tool_records_v9.jsonl",
    "self_report_records_v9.jsonl",
    "probe_format_records.jsonl",
    "register_format_records.jsonl",
    "carried_register_format_records.jsonl",
    "daytime_register_format_records.jsonl",
    "character_register_format_records.jsonl",
    "video_making_records.jsonl",
    "read_drills.jsonl",  # 先读后答教学数据（2026-11-23，365 条，见 docs/CHUNK5_PLAN.md §2.2b）
    "chunk7_drills.jsonl",  # 第 7 块：取经路/水帘洞 Q0 专攻 + Q2 空随身平衡（2026-11-24，135 条，见 docs/CHUNK7_DIAGNOSIS.md）
    "chunk8_drills.jsonl",  # 第 8 块：Q0 平衡 + Q3 昼夜 + 因果原态（2026-11-24，133 条，见 docs/CHUNK8_DIAGNOSIS.md）
    "chunk9_drills.jsonl",  # 第 9 块：带记忆前缀 25 条（环语境，见 docs/CHUNK9_DIAGNOSIS.md）；裸 Q3/Q2/Q0 0 条（数据已完备，不再加同类记录）
    "chunk10_drills.jsonl",  # 第 10 块：带记忆前缀 56 条（7 地 × 昼夜 × Q0/Q1/Q2/Q3；Q0 带 [Q1,Q2,Q3] 前缀 14 条破高老庄默认，Q3 昼夜最小对 7 组；见 docs/CHUNK10_DIAGNOSIS.md）
    "chunk11_drills.jsonl",  # 第 11 块：答后稳住 48 条（裸 42 + 记忆前缀 6；答案区两遍正确答案，专盯 s3000“首句对、续句翻车”；Q1 0 条；见 docs/CHUNK11_DIAGNOSIS.md）
    "chunk12_drills.jsonl",  # 第 12 块：探针态直击 48 条（裸 Q0 精确态 7 + 寄存器 Q0 精确态 7 + Q3 昼夜边界对 28 + Q3 探针态 1 + 记忆前缀 5；答案区两遍，专盯 s3300 Q3 探针与天宫 Q0；Q1 0 条；见 docs/CHUNK12_DIAGNOSIS.md）
    "chunk13_drills.jsonl",  # 第 13 块：清理包 3 条（第 12 块仅有的 3 条全新提示记录，单句版：天宫 Q0 记忆前缀第 2/5 步、取经路 Q3 记忆前缀第 2 步；底座 s3600；双句退役、全库约 70 个冲突清零，见 docs/CHUNK13_DIAGNOSIS.md）
    "chunk14_drills.jsonl",  # 第 14 块：Q2 随身 16 条（裸最小对 4 + 环缓存态 4 + 他地对比 6 + 多件随身 2；6 新 + 10 加权；空 7 非空 9；单句版；底座 s3900；另坍缩 read_drills 25 条两句 Q2 答案为单句，见 docs/CHUNK14_DESIGN.md）
    "chunk15_gated_drills.jsonl",  # 第 15 块：门控域标签 116 条（reasoning 56 + world 56 + control 4），显式 <reasoning>/<world> 标签修门控分类（见 docs/CHUNK15_DESIGN.md）
    "chunk15_h1_drills.jsonl",  # 第 15 块：H1 环缓存态 23 条（2026-12-08 修剪后；Q2 核心 21 + Q0 2；真实 loop_s4200 缓存行，见 docs/CHUNK15_DIAGNOSIS.md §2b/§5）
    "chunk16_drills.jsonl",  # 第 16 块：Q3 昼夜最小对比对 12 条（补缺格：7 地 × step 3 白天 / step 4 夜晚，随身固定金箍棒，裸；见 build_chunk16_drills.py）
)

# 第 16 块当块钻取流（2026-12-10，s4500 诊断 D1/D2 + 稀释修法简报）：
# 第 15 块 139 条（门控标签 116 + H1 23）是被稀释的受害者，第 16 块
# 重教；第 16 块 Q3 最小对比对 12 条是新记录（先修采样再加记录，同进
# 钻取流）。当块流只装当块记录，下一块再换（见简报 §1）。
CHUNK16_DRILL_FILES = (
    "chunk15_gated_drills.jsonl",
    "chunk15_h1_drills.jsonl",
    "chunk16_drills.jsonl",
)

_ZH = "零一二三四五六七八九十"

__all__ = [
    "RATIOS", "GATE_LEFT_DOMAINS", "GATE_RIGHT_DOMAINS", "WORLD_RECORD_FILES",
    "CHUNK16_DRILL_FILES",
    "project_root", "default_paths", "live_corpus_paths", "zh", "reasoning_text",
    "domain_texts", "drill_stream", "make_batch_fn", "GeneralistDataset",
    "StratifiedBatchSampler", "get_dataloader",
]


def project_root():
    """项目根目录（本文件上两级：training/ -> llm-project/）。"""
    return Path(__file__).resolve().parent.parent


def default_paths(root=None):
    """新布局下的默认语料路径：域 -> 文件列表（代码域为 glob 模式）。

    经典：data/raw/Xiyouji.txt + data/raw/classics_rulin.txt
          + data/raw/classics_honglou.txt（2026-11-23 起）
    代码：项目根目录下全部 .py（排除 __pycache__/archive/legacy）
    对话：data/processed/dialogue_pilot.txt
    常识：data/processed/knowledge_wiki.txt + knowledge_youxue.txt
    世界：data/processed/ 下的 WORLD_RECORD_FILES（.jsonl，取 "text" 字段）
    推理：现生成，不读文件。
    """
    root = Path(root) if root is not None else project_root()
    raw, proc = root / "data" / "raw", root / "data" / "processed"
    return {
        "经典": [raw / "Xiyouji.txt", raw / "classics_rulin.txt",
                 raw / "classics_honglou.txt"],
        "代码": [str(root / "**" / "*.py")],
        "对话": [proc / "dialogue_pilot.txt"],
        "常识": [proc / "knowledge_wiki.txt", proc / "knowledge_youxue.txt"],
        "世界": [proc / name for name in WORLD_RECORD_FILES],
    }


def live_corpus_paths():
    """过渡期 live 语料路径（~/workspace/dual_sft + ~/workspace/omega-chat），
    与 generalist_pilot_train.py 的加载位置完全一致。训练器在切到新
    data/ 布局之前用这个。"""
    dual_sft = Path.home() / "workspace" / "dual_sft"
    mirror = Path.home() / "workspace" / "omega-chat"
    corpus = dual_sft / "generalist_corpus"
    return {
        "经典": [mirror / "Xiyouji.txt", corpus / "classics_rulin.txt",
                 corpus / "classics_honglou.txt"],
        "代码": [str(mirror / "**" / "*.py")],
        "对话": [corpus / "dialogue_pilot.txt"],
        "常识": [corpus / "knowledge_wiki.txt", corpus / "knowledge_youxue.txt"],
        "世界": [dual_sft / name for name in WORLD_RECORD_FILES],
    }


def _paths_available(paths):
    """default_paths() 指向的文件是否都在磁盘上（glob 模式算命中文件数）。"""
    for entries in paths.values():
        for entry in entries:
            entry = str(entry)
            if any(ch in entry for ch in "*?["):
                if not glob.glob(entry, recursive=True):
                    return False
            elif not Path(entry).exists():
                return False
    return True


def resolve_paths(paths=None, root=None):
    """选一套可用的语料路径：显式 paths > data/ 新布局 > live 语料。

    data/ 布局缺文件时回落到 live_corpus_paths() 并打印一行说明
    （Agent D 还在搬 data/，过渡期训练不断档）。
    """
    if paths is not None:
        return dict(paths)
    default = default_paths(root)
    if _paths_available(default):
        return default
    print("data/ 语料不完整，回落到 live 语料 "
          "(~/workspace/dual_sft + ~/workspace/omega-chat)")
    return live_corpus_paths()


def zh(n):
    """0-99 整数 -> 中文读法（与协议记录同款，不用阿拉伯数字）。"""
    if n < 10:
        return _ZH[n]
    tens, ones = divmod(n, 10)
    head = "十" if tens == 1 else _ZH[tens] + "十"
    return head + (_ZH[ones] if ones else "")


def reasoning_text(seed=7):
    """中文算术/抄写/记忆格式文本（现生成，种子固定，与协议同分布）。"""
    rng = np.random.default_rng(seed)
    lines = []
    for _ in range(400):
        a, b = int(rng.integers(1, 20)), int(rng.integers(1, 20))
        lines.append(f"问：{zh(a)}加{zh(b)}等于几？答案是{zh(a + b)}。")
    for _ in range(200):
        a, b = int(rng.integers(2, 10)), int(rng.integers(2, 10))
        lines.append(f"问：{zh(a)}乘{zh(b)}等于几？答案是{zh(a * b)}。")
    for _ in range(300):  # 减法（2026-11-12 补）：被减数 1..19，减数 ≤ 被减数，结果非负
        a = int(rng.integers(1, 20))
        b = int(rng.integers(1, a + 1))
        lines.append(f"问：{zh(a)}减{zh(b)}等于几？答案是{zh(a - b)}。")
    for _ in range(200):  # 除法（2026-11-12 补）：整除，商 1..9
        b = int(rng.integers(2, 10))
        k = int(rng.integers(1, 10))
        lines.append(f"问：{zh(b * k)}除以{zh(b)}等于几？答案是{zh(k)}。")
    for _ in range(200):
        w = rng.choice(["苹果", "花果山", "金箍棒", "蟠桃", "南海", "取经路"])
        lines.append(f"记住这个词：{w}。")
        lines.append(f"刚才让你记住什么。{w}。")
    return "\n".join(lines) + "\n"


def _read_text_files(entries):
    """读一批文本文件/ glob 模式，拼成一个字符串。"""
    parts = []
    for entry in entries:
        entry = str(entry)
        if any(ch in entry for ch in "*?["):
            files = sorted(glob.glob(entry, recursive=True))
        else:
            files = [entry]
        for f in files:
            p = Path(f)
            if "__pycache__" in p.parts or "/archive/" in str(p) or "/legacy/" in str(p):
                continue
            parts.append(p.read_text(encoding="utf-8"))
    return "".join(parts)


def _read_world_records(entries):
    """读一批世界域 .jsonl 记录文件，取每条的 "text" 字段拼成文本。

    返回 (text, mask)：mask 是与 text 逐字符对齐的 list[bool]（答案区
    掩码，供先读后答的答案区 loss 用，见 docs/Q0_TEACHING_DESIGN.md §3
    改动 A）。有合法 answer_start 的记录，答案区 [answer_start,
    len(text)) 为 True，其余为 False；无 answer_start 或 answer_start
    非法的旧记录（工具调用叙事、做视频经验）整条为 True（全序列 loss，
    旧行为）。记录间的 "\\n" 分隔符为 False。
    """
    world = []
    mask = []
    for entry in entries:
        with open(entry, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec["text"]
                if world:
                    world.append("\n")
                    mask.append(False)
                start = rec.get("answer_start")
                if (not isinstance(start, int) or isinstance(start, bool)
                        or start < 0 or start > len(text)):
                    # 无答案边界的旧记录：整条计 loss（旧行为）
                    mask.extend([True] * len(text))
                else:
                    mask.extend([False] * int(start))
                    mask.extend([True] * (len(text) - int(start)))
                world.append(text)
    return "".join(world), mask


def drill_stream(tok, paths=None, root=None):
    """当块钻取流（第 16 块）：CHUNK16_DRILL_FILES 三个文件单独拼成的
    token 流，不混进世界大流。

    返回 (ids, mask, spans)：ids 是 token id 张量；mask 是逐 token 的
    答案区掩码（True = 答案区）；spans 是每条记录的答案区 token 区间
    [(ans_start, ans_end), ...]（半开），供答案锚定采样用。字符级分词
    器一字一 token，字符下标即 token 下标。

    缺文件时 FileNotFoundError（不静默回落：钻取流是第 16 块配方的
    一部分，缺了它训练仍会跑，但跑的是旧配方）。
    """
    paths = resolve_paths(paths, root)
    entries = [p for p in paths["世界"]
               if Path(p).name in CHUNK16_DRILL_FILES]
    have = {Path(p).name for p in entries}
    missing = [n for n in CHUNK16_DRILL_FILES if n not in have]
    if missing:
        raise FileNotFoundError(
            f"drill stream files missing: {missing} "
            f"(resolved world paths: {paths['世界']})")
    text, mask = _read_world_records(entries)
    ids = torch.from_numpy(np.asarray(tok.encode(text), dtype=np.int64))
    assert len(mask) == len(ids), (
        f"drill answer mask length {len(mask)} != "
        f"drill token count {len(ids)}")
    # 逐条编码算偏移：记录间 "\n" 分隔符占 1 字符（与 _read_world_records
    # 的拼接方式一致）；字符下标即 token 下标。
    spans = []
    off = 0
    for entry in entries:
        with open(entry, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                n = len(rec["text"])
                start = rec.get("answer_start")
                if (not isinstance(start, int) or isinstance(start, bool)
                        or start < 0 or start > n):
                    raise ValueError(
                        f"drill record without valid answer_start: "
                        f"{entry} :: {rec['text'][:60]!r}")
                spans.append((off + int(start), off + n))
                off += n + 1  # +1 为记录间 "\n"
    return ids, torch.from_numpy(np.asarray(mask, dtype=bool)), spans


def domain_texts(tok, paths=None, root=None, return_answer_masks=False):
    """把 6 个域的文本编码成 token id 张量：{域名: torch.LongTensor}。

    paths: 域 -> 文件/glob 列表，缺省用 resolve_paths()（先 data/ 布局，
    缺文件回落 live 语料）。每个域至少 200 token，否则报错。每次调用
    都从磁盘重读（启动/续跑重建语料，见模块 docstring）。

    return_answer_masks=True 时多返回一个答案掩码 dict（目前只有
    "世界" 域）：{域名: torch.BoolTensor}，与对应域的 token id 逐
    token 对齐（字符级分词器一字一 token，无 BOS/EOS）；True =
    答案区 token。返回 (ids, masks)。其他域无掩码，训练时默认全 True。
    """
    paths = resolve_paths(paths, root)
    texts = {}
    texts["经典"] = _read_text_files(paths["经典"])
    texts["代码"] = _read_text_files(paths["代码"])
    texts["对话"] = _read_text_files(paths["对话"])
    texts["推理"] = reasoning_text()
    texts["常识"] = _read_text_files(paths["常识"])
    texts["世界"], world_mask = _read_world_records(paths["世界"])
    ids = {}
    for name, text in texts.items():
        arr = np.asarray(tok.encode(text), dtype=np.int64)
        assert len(arr) > 200, f"domain {name} too short: {len(arr)}"
        ids[name] = torch.from_numpy(arr)
        print(f"domain {name}: {len(text)} chars -> {len(arr)} tokens")
    if not return_answer_masks:
        return ids
    assert len(world_mask) == len(ids["世界"]), (
        f"world answer mask length {len(world_mask)} != "
        f"world token count {len(ids['世界'])}")
    masks = {"世界": torch.from_numpy(np.asarray(world_mask, dtype=bool))}
    return ids, masks


def _batch_counts(weights, batch_size):
    """Largest-remainder counts: every domain appears in every batch in
    proportion (min 1 when batch_size >= n_domains). Fixes the old
    multinomial draw, where a 20%-weight domain could get 0 or 3 rows
    in an 8-row batch by chance.（与 NumPy 版逐行一致。）"""
    raw = np.asarray(weights, dtype=np.float64) * batch_size
    counts = np.floor(raw).astype(int)
    remainder = int(batch_size - counts.sum())
    order = np.argsort(-(raw - counts))
    for i in order[:remainder]:
        counts[i] += 1
    return counts


def _domain_gate_value(name):
    return 1.0 if name in GATE_LEFT_DOMAINS else 0.0


def _anchored_start(rng, ans_start, ans_end, stream_len, seq_len):
    """在保证答案区 [ans_start, ans_end) 完整落在 [s, s+seq_len) 内的
    起点区间里均匀取一个起点：s ∈ [ans_end - seq_len, ans_start]，
    再夹到合法窗口起点范围 [0, stream_len - seq_len - 2]（与
    make_batch_fn 的均匀采样取同一合法范围）。
    答案比窗口长时退回包含答案起点的最近合法起点（第 16 块记录
    的答案都只有个位数 token，不会走到这条路）。"""
    lo = max(0, ans_end - seq_len)
    hi = min(ans_start, stream_len - seq_len - 2)
    if hi < lo:
        return int(min(max(ans_start, 0), stream_len - seq_len - 2))
    return int(rng.integers(lo, hi + 1))


def _drill_row(rng, drill, seq_len):
    """从钻取流抽一行：先均匀抽一条记录，再答案锚定取窗口起点。
    返回 (s, inputs, targets, loss_mask)：s 是窗口起点（测试用）；
    loss_mask 只留答案区 token（目标侧位移，与 make_batch_fn 的
    世界域行同一语义）。"""
    drill_ids, drill_mask, spans = drill
    if len(drill_ids) < seq_len + 2:
        raise ValueError(
            f"drill stream too short: {len(drill_ids)} < {seq_len + 2}")
    ai = int(rng.integers(0, len(spans)))
    ans_start, ans_end = spans[ai]
    s = _anchored_start(rng, ans_start, ans_end, len(drill_ids), seq_len)
    inputs = torch.as_tensor(drill_ids[s:s + seq_len], dtype=torch.long)
    targets = torch.as_tensor(drill_ids[s + 1:s + seq_len + 1], dtype=torch.long)
    loss_mask = torch.as_tensor(drill_mask[s + 1:s + seq_len + 1],
                                dtype=torch.bool)
    return s, inputs, targets, loss_mask


def make_batch_fn(ids, seq_len, batch_size=8, seed=7, answer_masks=None,
                  drill=None):
    """按 RATIOS 分层采样一个 batch_fn(rng) -> (inputs, targets, gate_targets)。

    每批各域条数固定（最大余数法，每域每批至少 1 条，batch>=6 时），
    域内窗口随机，批内顺序打乱。第三返回值 gate 是门的监督目标
    (B, S)：左支域 1.0，世界域 0.0；train_steps 只在 merge=gated 时
    把它传给 loss。注意：训练器传进来的 r 就是它自己的 rng；这里
    用独立 rng 抽域，保证配比不受训练 rng 影响。

    answer_masks：domain_texts(return_answer_masks=True) 返回的掩码
    dict（目前只有 "世界" 域），与对应域的 token id 逐 token 对齐。
    给出时 batch_fn 多返回第四个张量 loss_mask (B, S) 布尔：世界域
    行只保留答案区 token（目标侧：targets[i] = arr[s+1+i]，掩码取
    同一位移后的答案区），其他域全 True。不给时保持原有的三元组返回
    （全序列 loss，旧行为）。

    drill：drill_stream() 返回的 (drill_ids, drill_mask, spans)。
    给出时每批 2 行世界里 1 行固定给钻取流（第 16 块稀释修法 §1）：
    先均匀抽一条钻取记录，再答案锚定取窗口起点（§2），该行只对答案
    区算 loss（§3，掩码取自 drill_mask）。另 1 行世界行照旧走世界
    大流；总世界行数、v3 配比、门监督目标（世界域 0.0）都不变。
    drill 必须与 answer_masks 同给（钻取行只计答案区 loss 是配方
    的一部分），否则 ValueError。

    与 NumPy 版同一签名、同一采样数学；返回值改成 torch 张量
    （inputs/targets long，gate_targets float32），直接喂模型。
    """
    names = [n for n, _ in RATIOS]
    weights = np.asarray([w for _, w in RATIOS], dtype=np.float64)
    weights = weights / weights.sum()
    rng = np.random.default_rng(seed)
    counts = _batch_counts(weights, batch_size)
    if answer_masks is not None:
        for name, m in answer_masks.items():
            if len(m) != len(ids[name]):
                raise ValueError(
                    f"answer mask for {name}: length {len(m)} != "
                    f"domain token count {len(ids[name])}")
    if drill is not None:
        if answer_masks is None:
            raise ValueError(
                "drill sampling requires answer_masks: drill rows only "
                "count answer-region loss (CHUNK16 dilution fix §3)")
        drill_ids, drill_mask, drill_spans = drill
        if len(drill_ids) != len(drill_mask):
            raise ValueError(
                f"drill mask length {len(drill_mask)} != "
                f"drill token count {len(drill_ids)}")
        if not drill_spans:
            raise ValueError("drill stream has no answer spans")

    def batch_fn(r=None):
        inputs, targets, gate, loss_mask = [], [], [], []
        for d, c in enumerate(counts):
            arr = ids[names[d]]
            t = _domain_gate_value(names[d])
            row_mask = None if answer_masks is None else answer_masks.get(names[d])
            for wi in range(int(c)):
                if drill is not None and names[d] == "世界" and wi == 0:
                    # 当块钻取行：每批第 1 行世界行固定给钻取流。
                    _, din, dtg, dlm = _drill_row(rng, drill, seq_len)
                    inputs.append(din)
                    targets.append(dtg)
                    gate.append(torch.full((seq_len,), t, dtype=torch.float32))
                    loss_mask.append(dlm)
                    continue
                s = int(rng.integers(0, len(arr) - seq_len - 1))
                inputs.append(torch.as_tensor(arr[s:s + seq_len], dtype=torch.long))
                targets.append(torch.as_tensor(arr[s + 1:s + seq_len + 1], dtype=torch.long))
                gate.append(torch.full((seq_len,), t, dtype=torch.float32))
                if row_mask is None:
                    loss_mask.append(torch.ones(seq_len, dtype=torch.bool))
                else:
                    # 目标侧掩码：targets[i] 对应 arr[s+1+i]，只留答案区
                    loss_mask.append(torch.as_tensor(
                        row_mask[s + 1:s + seq_len + 1], dtype=torch.bool))
        order = rng.permutation(len(inputs))
        packed = (torch.stack([inputs[i] for i in order]),
                  torch.stack([targets[i] for i in order]),
                  torch.stack([gate[i] for i in order]))
        if answer_masks is None:
            return packed
        return packed + (torch.stack([loss_mask[i] for i in order]),)

    return batch_fn


def _encode_index(domain_idx, start):
    """把 (域下标, 窗口起点) 编成一个 int，供 Sampler/Dataset 之间传递。"""
    return (int(domain_idx) << 32) | int(start)


def _decode_index(index):
    return int(index) >> 32, int(index) & 0xFFFFFFFF


class GeneralistDataset(Dataset):
    """一域一窗口的序列数据集：__getitem__ 取一个编码下标。

    下标由 StratifiedBatchSampler 产生（域下标 << 32 | 窗口起点），
    所以分层配比由 sampler 保证，dataset 本身只负责切窗口。
    __getitem__ 返回 (input, target, gate_target)，形状
    (S,) / (S,) / (S,)——input/target long，gate float32。
    """

    def __init__(self, ids, seq_len, seed=7):
        self.names = [n for n, _ in RATIOS]
        self.seq_len = int(seq_len)
        self.seed = seed
        self.ids = {}
        for name in self.names:
            arr = torch.as_tensor(ids[name], dtype=torch.long)
            if len(arr) < seq_len + 2:
                raise ValueError(f"domain {name} too short for seq_len {seq_len}")
            self.ids[name] = arr
        # 各域可用窗口数（分层 sampler 用它定每批的随机起点范围）。
        self.windows = {name: len(arr) - seq_len - 1 for name, arr in self.ids.items()}

    def __len__(self):
        return int(sum(self.windows.values()))

    def __getitem__(self, index):
        d, s = _decode_index(index)
        name = self.names[d]
        arr = self.ids[name]
        inputs = arr[s:s + self.seq_len]
        targets = arr[s + 1:s + self.seq_len + 1]
        gate = torch.full((self.seq_len,), _domain_gate_value(name),
                          dtype=torch.float32)
        return inputs, targets, gate


class StratifiedBatchSampler(Sampler):
    """按 RATIOS 分层抽批的 sampler：每批各域条数固定（最大余数法）。

    每批先按 _batch_counts 定各域条数，再在各域内随机取窗口起点，
    最后把批内顺序打乱——与 make_batch_fn 同一采样数学，只是
    以 DataLoader batch_sampler 的形式实现。num_batches 是每轮
    的批数（训练器步数制时一般不用 DataLoader，见 get_dataloader）。
    """

    def __init__(self, dataset, batch_size=8, seed=7, num_batches=100):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        names = dataset.names
        weights = np.asarray([w for _, w in RATIOS], dtype=np.float64)
        weights = weights / weights.sum()
        self.counts = _batch_counts(weights, self.batch_size)
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            for d, c in enumerate(self.counts):
                name = self.dataset.names[d]
                for _ in range(int(c)):
                    s = int(self.rng.integers(0, self.dataset.windows[name]))
                    batch.append(_encode_index(d, s))
            order = self.rng.permutation(len(batch))
            yield [batch[i] for i in order]


def _collate(batch):
    inputs, targets, gate = zip(*batch)
    return (torch.stack(list(inputs)), torch.stack(list(targets)),
            torch.stack(list(gate)))


def _load_default_tokenizer():
    """从 data/processed/generalist_vocab.json（回落 live 版）建 CharTokenizer。"""
    from tokenizer import CharTokenizer
    candidates = [
        project_root() / "data" / "processed" / "generalist_vocab.json",
        Path.home() / "workspace" / "dual_sft" / "generalist_vocab.json",
    ]
    for path in candidates:
        if path.exists():
            meta = json.loads(path.read_text(encoding="utf-8"))
            assert meta["type"] == "char"
            return CharTokenizer(meta["chars"])
    raise FileNotFoundError(
        "generalist_vocab.json not found in data/processed/ or ~/workspace/dual_sft/")


def get_dataloader(ids=None, tok=None, paths=None, root=None, seq_len=128,
                   batch_size=8, seed=7, num_workers=0, num_batches=100,
                   pin_memory=False):
    """建一个分层采样的 DataLoader，每批返回 (inputs, targets, gate_targets)。

    ids 不给时用 tok（不给则自动加载默认词表）+ resolve_paths() 从磁盘
    建语料。num_batches 是每轮的批数——训练器是步数制（train() 默认
    走 make_batch_fn），DataLoader 主要供评测/抽查与 epoch 制调用；
    跑满 300 步请传 num_batches=300 或直接循环 dataloader。
    num_workers>0 时 dataset 的张量在子进程间共享（只读），安全。
    """
    if ids is None:
        if tok is None:
            tok = _load_default_tokenizer()
        ids = domain_texts(tok, paths=paths, root=root)
    dataset = GeneralistDataset(ids, seq_len=seq_len, seed=seed)
    sampler = StratifiedBatchSampler(dataset, batch_size=batch_size,
                                     seed=seed, num_batches=num_batches)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=_collate,
                      num_workers=num_workers, pin_memory=pin_memory)
