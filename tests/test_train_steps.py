"""resolve_steps 回归测试：--resume 省略 --steps 时不得回落到配置步数。

2026-12-10 事故：第 16 块后半段应跑 150 步（150→300），实际跑了 300 步
（150→450）；第 17 块后半段应跑 15,000 步（15,000→30,000），实际只跑
了 300 步（15,000→15,300）。根因在 scripts/train.py：命令行没给
--steps 时，cfg["steps"] 留在 train_default.yaml 的 300，trainer 的
`steps = schedule_total - start_step` 自动算剩余步数分支（steps is None）
永远走不到。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from train import resolve_steps


def test_explicit_steps_wins():
    assert resolve_steps(150, None, 300) == 150
    assert resolve_steps(150, "some_last.pt", 300) == 150


def test_resume_without_steps_returns_none():
    # 关键回归：续跑省略 --steps 必须返回 None，绝不能回落到配置的 300。
    assert resolve_steps(None, "some_last.pt", 300) is None
    assert resolve_steps(None, "some_last.pt", None) is None


def test_fresh_run_without_steps_uses_config():
    assert resolve_steps(None, None, 300) == 300
    assert resolve_steps(None, None, None) is None
