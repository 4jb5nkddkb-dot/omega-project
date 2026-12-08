"""训练 checkpoint 的可靠性与断点续训回归测试。"""
from __future__ import annotations

import copy

import pytest
import torch

from model.checkpoint import (expand_state_dict_for_vocab_growth,
                              load_checkpoint, save_checkpoint)
from model.transformer import DualTransformer
from training.optimizer import build_optimizer
from training.trainer import _restore_optimizer_state, train


def _tiny_model(vocab_size=32):
    return DualTransformer(
        d_model=8, n_blocks=2, n_heads=2, n_kv_heads=1,
        merge_method="single", vocab_size=vocab_size, max_seq=32,
        tie_embeddings=True, dropout=0.0, use_rms=True,
        pos_mode="rope", ff_mode="swiglu", n_stem_blocks=1,
    )


def _trained_model_and_optimizer():
    model = _tiny_model()
    optimizer = build_optimizer(model, lr=1e-3, weight_decay=0.01)
    tokens = torch.randint(0, 32, (2, 8))
    loss = model(tokens).square().mean()
    loss.backward()
    optimizer.step()
    return model, optimizer


def test_optimizer_state_is_mapped_by_parameter_identity(tmp_path):
    model, optimizer = _trained_model_and_optimizer()
    path = save_checkpoint(model, optimizer, tmp_path / "state.pt", step=1)
    saved = load_checkpoint(path)["optimizer"]
    named = dict(model.named_parameters())

    assert set(saved["m"]) == set(named)
    assert set(saved["v"]) == set(named)
    for name, parameter in named.items():
        state = optimizer.state[parameter]
        assert saved["m"][name].shape == parameter.shape
        assert saved["v"][name].shape == parameter.shape
        assert torch.equal(saved["m"][name], state["exp_avg"])
        assert torch.equal(saved["v"][name], state["exp_avg_sq"])


def test_save_expands_step_placeholder(tmp_path):
    model, optimizer = _trained_model_and_optimizer()
    path = save_checkpoint(model, optimizer, tmp_path / "tiny_s<N>.pt", step=7)

    assert path == tmp_path / "tiny_s7.pt"
    assert path.exists()
    assert not (tmp_path / "tiny_s<N>.pt").exists()
    assert load_checkpoint(path)["step"] == 7


def test_atomic_save_preserves_existing_file_on_failure(tmp_path, monkeypatch):
    model, optimizer = _trained_model_and_optimizer()
    target = save_checkpoint(model, optimizer, tmp_path / "atomic.pt", step=7)
    original = target.read_bytes()

    def fail_save(*args, **kwargs):
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        save_checkpoint(model, optimizer, target, step=8)

    assert target.read_bytes() == original
    assert load_checkpoint(target)["step"] == 7
    assert list(tmp_path.glob(".atomic.pt.*.tmp")) == []


def _constant_batch_fn(_rng=None):
    tokens = torch.arange(16, dtype=torch.long).reshape(2, 8) % 32
    return tokens, (tokens + 1) % 32


def _train_kwargs():
    return dict(
        batch_fn=_constant_batch_fn, lr=1e-3, schedule="constant",
        warmup_steps=0, weight_decay=0.01, max_grad_norm=1.0,
        label_smoothing=0.0, gate_loss_weight=0.0, seed=7,
        device="cpu", log_every=100,
    )


def test_resume_matches_uninterrupted_training_and_updates_last(tmp_path):
    torch.manual_seed(11)
    initial = _tiny_model()
    uninterrupted = copy.deepcopy(initial)
    split = copy.deepcopy(initial)

    train(uninterrupted, steps=3, total_steps=3, save_every=0, **_train_kwargs())
    pattern = tmp_path / "tiny_s<N>.pt"
    train(split, steps=2, total_steps=3, save_every=1,
          checkpoint_path=pattern, **_train_kwargs())

    mid = load_checkpoint(tmp_path / "tiny_s2_last.pt")
    assert mid["step"] == 2
    assert mid["extra"]["schedule_total_steps"] == 3

    resumed = copy.deepcopy(initial)
    train(resumed, steps=None, resume_from=tmp_path / "tiny_s2_last.pt",
          total_steps=3, save_every=1, checkpoint_path=pattern, **_train_kwargs())

    final = load_checkpoint(tmp_path / "tiny_s3.pt")
    final_last = load_checkpoint(tmp_path / "tiny_s3_last.pt")
    assert final["step"] == final_last["step"] == 3
    assert not (tmp_path / "tiny_s<N>.pt").exists()
    assert not (tmp_path / "tiny_s<N>_last.pt").exists()

    reference = uninterrupted.state_dict()
    actual = resumed.state_dict()
    assert reference.keys() == actual.keys()
    for name in reference:
        assert torch.equal(reference[name], actual[name]), name


def test_vocab_growth_init_from_smaller_checkpoint(tmp_path):
    """词表扩张回归（第 15 块：4619 -> 4621）：32 词表检查点 --init
    到 34 词表模型，旧 emb 行逐值相等、新行有限、能跑一步优化器。"""
    small, optimizer = _trained_model_and_optimizer()
    path = save_checkpoint(small, optimizer, tmp_path / "small.pt", step=1)
    ckpt = load_checkpoint(path)

    big = _tiny_model(vocab_size=34)
    expanded = expand_state_dict_for_vocab_growth(big, ckpt["model"])
    assert torch.equal(expanded["emb"][:32], small.state_dict()["emb"])
    assert torch.isfinite(expanded["emb"][32:]).all()

    result = train(big, steps=1, total_steps=1, init_from=path,
                   save_every=0, **_train_kwargs())
    assert result["completed_step"] == 1
    assert big.emb.shape == (34, 8)
    assert torch.isfinite(big.emb).all()


def test_vocab_growth_resume_from_smaller_checkpoint(tmp_path):
    """词表扩张回归（--resume 断点续跑）：32 词表检查点续跑到 34 词表
    模型，模型与 Adam m/v 的旧行逐值复制、新行（模型行按初始化、
    优化器行置零），能跑完剩余步数。"""
    small, optimizer = _trained_model_and_optimizer()
    pattern = tmp_path / "tiny_s<N>.pt"
    path = save_checkpoint(small, optimizer, pattern, step=1,
                           extra={"schedule_total_steps": 2})
    ckpt = load_checkpoint(path)
    saved_m = ckpt["optimizer"]["m"]["emb"]
    saved_v = ckpt["optimizer"]["v"]["emb"]

    big = _tiny_model(vocab_size=34)
    expanded = expand_state_dict_for_vocab_growth(big, ckpt["model"])
    assert torch.equal(expanded["emb"][:32], small.state_dict()["emb"])
    assert torch.isfinite(expanded["emb"][32:]).all()

    big_opt = build_optimizer(big, lr=1e-3, weight_decay=0.01)
    _restore_optimizer_state(big, big_opt, ckpt["optimizer"])
    assert big_opt.state[big.emb]["exp_avg"].shape == (34, 8)
    assert torch.equal(big_opt.state[big.emb]["exp_avg"][:32], saved_m)
    assert torch.equal(big_opt.state[big.emb]["exp_avg"][32:],
                       torch.zeros(2, 8))
    assert torch.equal(big_opt.state[big.emb]["exp_avg_sq"][:32], saved_v)
    assert torch.equal(big_opt.state[big.emb]["exp_avg_sq"][32:],
                       torch.zeros(2, 8))

    result = train(big, steps=None, resume_from=path, total_steps=2,
                   save_every=1, checkpoint_path=pattern, **_train_kwargs())
    assert result["start_step"] == 1
    assert result["completed_step"] == 2
    final = load_checkpoint(tmp_path / "tiny_s2.pt")
    assert final["config"]["vocab_size"] == 34
    assert final["model"]["emb"].shape == (34, 8)
    assert final["optimizer"]["m"]["emb"].shape == (34, 8)
