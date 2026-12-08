"""检查点读写（.pt 格式）。

格式（见 CONTRACT.md，与 NumPy `.npz` 的 `p_/m_/v_/meta_json`
一一对应，供 `scripts/convert_npz_to_pt.py` 做 1:1 转换）：

    {
      "model": state_dict,            # 键名与 NumPy 参数名完全一致
      "optimizer": {"m": {name: tensor}, "v": {name: tensor}, "t": int}
                     | None,         # NumPy 式命名：m/v = Adam exp_avg/exp_avg_sq
      "step": int,
      "config": dict,                # DualTransformer.config()
      "extra": dict,
      "rng_state": ...,              # 原样存放（一般为 torch.get_rng_state()）
    }

恢复时的教训（2026-11-21，NumPy chunk 3 OOM）：续跑只加载检查点
一次。本模块的 `read_checkpoint_meta` 用 `map_location="meta"`
只读 pickle 头与元数据、不读 1 GB 的参数数据，供续跑前恢复
flags 与步数；`load_checkpoint` 完整读一次后调用方应立即 `del`。
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def resolve_checkpoint_path(path, step: int) -> Path:
    """把 checkpoint 路径中的 ``<N>`` 展开为当前累计步数。"""
    return Path(str(path).replace("<N>", str(int(step))))


def _optimizer_state_to_np_style(model: nn.Module, optimizer) -> dict | None:
    """把 torch AdamW 的 state 转成 NumPy 式 ``{"m", "v", "t"}``。

    必须按参数对象映射到名字，不能把 ``state_dict`` 的序号当作
    ``named_parameters()`` 的序号：AdamW 的 decay/no-decay 分组会重排参数。
    已整理好的 NumPy 风格 dict（转换脚本等场景）原样保留。
    """
    if optimizer is None:
        return None
    if isinstance(optimizer, dict):
        return {"m": optimizer["m"], "v": optimizer["v"], "t": int(optimizer["t"])}
    names_by_id = {id(p): name for name, p in model.named_parameters()}
    m, v, t = {}, {}, 0
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            state = optimizer.state.get(parameter, {})
            if "exp_avg" not in state:
                continue
            try:
                name = names_by_id[id(parameter)]
            except KeyError as exc:
                raise ValueError("optimizer contains a parameter not owned by model") from exc
            m[name] = state["exp_avg"].detach().cpu().clone()
            v[name] = state["exp_avg_sq"].detach().cpu().clone()
            step = state.get("step")
            if step is not None:
                t = max(t, int(torch.as_tensor(step).item()))
    return {"m": m, "v": v, "t": t}


def save_checkpoint(model: nn.Module, optimizer, path, step: int,
                    extra: dict | None = None, rng_state: Any = None) -> Path:
    """原子保存 checkpoint，展开 ``<N>`` 并返回实际写出的路径。

    先在同目录写临时文件，再用 ``os.replace`` 替换目标；序列化或写盘
    失败时删除临时文件，不破坏已有 checkpoint。
    """
    target = resolve_checkpoint_path(path, step)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": _optimizer_state_to_np_style(model, optimizer),
        "step": int(step),
        "config": model.config() if hasattr(model, "config") else {},
        "extra": dict(extra) if extra else {},
        "rng_state": rng_state,
    }
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def load_checkpoint(path) -> dict:
    """完整读回一个 .pt 检查点 dict（torch.load，map_location="cpu"）。

    调用方恢复模型与优化器后应立即 `del` 返回的 dict（只加载一次，
    不要像 NumPy 旧续跑那样读三遍）。
    """
    return torch.load(path, map_location="cpu", weights_only=False)


def expand_state_dict_for_vocab_growth(model: nn.Module, saved_state: dict) -> dict:
    """把旧词表检查点的 state_dict 展开到当前模型的词表尺寸。

    只允许词表增长（检查点词表 < 模型词表）：词表参数（`emb`，不 tie
    时还有 `lm_head.weight`）的旧行逐值原样复制，新行按模型的
    `_init_weights` 分布初始化（gpt2 风格 std=0.02，否则 std=1.0）；
    其它参数形状必须完全一致。不是词表增长的形状不匹配在这里报
    ValueError；缺键或多余的键交给后续 `load_state_dict(strict=True)`。
    """
    model_state = model.state_dict()
    out = {}
    for name, saved in saved_state.items():
        if name not in model_state:
            raise ValueError(f"checkpoint has unexpected parameter {name!r}")
        want = model_state[name]
        if saved.shape == want.shape:
            out[name] = saved
            continue
        if (name in ("emb", "lm_head.weight") and saved.dim() == 2
                and want.dim() == 2 and saved.shape[1] == want.shape[1]
                and saved.shape[0] < want.shape[0]):
            grown = torch.empty_like(want)
            grown[: saved.shape[0]] = saved
            std = 0.02 if getattr(model, "init_style", "gpt2") == "gpt2" else 1.0
            with torch.no_grad():
                nn.init.normal_(grown[saved.shape[0]:], std=std)
            out[name] = grown
            continue
        raise ValueError(
            f"checkpoint parameter {name!r} shape mismatch: "
            f"checkpoint has {tuple(saved.shape)}, "
            f"model has {tuple(want.shape)}")
    return out


def read_checkpoint_meta(path) -> dict:
    """只读检查点的小元数据（config/step/extra），不加载参数数组。

    用 `map_location="meta"` 实现：只解析 pickle 头与张量元信息，
    1 GB 的参数数据不读入内存。返回 {"config", "step", "extra",
    "has_optimizer", "format_version"}。
    """
    payload = torch.load(path, map_location="meta", weights_only=False)
    return {
        "config": payload.get("config", {}),
        "step": int(payload.get("step", 0)),
        "extra": payload.get("extra", {}),
        "has_optimizer": payload.get("optimizer") is not None,
        "format_version": 1,
    }


def last_checkpoint_path(path) -> Path:
    """最佳检查点路径对应的 latest-state 路径：`<stem>_last.pt`
   （与 NumPy `last_checkpoint_path` 的 `<stem>_last.npz` 同规则）。"""
    p = Path(path)
    return p.with_name(f"{p.stem}_last{p.suffix}")
