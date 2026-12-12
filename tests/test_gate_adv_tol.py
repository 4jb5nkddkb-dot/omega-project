"""不退步门容差回归测试（2026-12-11 第 19 块 gate_fail）。

第 19 块半程（15,000 步）对抗 15/17，基线是第 18 块块末
（30,000 步）16/17，旧条件 adv_gate < prev_adv 直接止损。
半程对块末口径不对等，贴天花板低 1 分属预期抖动；用户定
容差默认 1：低于块末超过 1 分才拦，真退步 2 分仍拦得住。
顺带钉住 --no-adv-regress 开关真的接上（此前 args.adv_regress
从未被检查，关门参数是死的）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_chunks import adv_regress_fail


def test_chunk19_case_passes_with_tol_1():
    # 第 19 块实测：半程 15 对块末 16，容差 1 -> 过
    assert adv_regress_fail(15, 16, 1) is None


def test_real_regression_still_blocked():
    # 低 2 分是真退步，容差 1 拦得住
    assert adv_regress_fail(14, 16, 1) is not None
    assert adv_regress_fail(0, 16, 1) is not None


def test_equal_or_better_passes():
    assert adv_regress_fail(16, 16, 1) is None
    assert adv_regress_fail(17, 16, 1) is None
    assert adv_regress_fail(15, 15, 1) is None


def test_tol_zero_is_old_strict_rule():
    assert adv_regress_fail(15, 16, 0) is not None
    assert adv_regress_fail(16, 16, 0) is None


def test_no_baseline_or_no_score_never_blocks():
    # 第 16 块情形：台账里没有上一块块末分，不比
    assert adv_regress_fail(3, None, 1) is None
    # 对抗评测没跑出分由另一条底线管，这里不重复拦
    assert adv_regress_fail(None, 16, 1) is None


def test_disabled_switch_really_disables():
    # --no-adv-regress：多低都不拦（此前开关没接上，是死的）
    assert adv_regress_fail(0, 16, 1, enabled=False) is None
    assert adv_regress_fail(0, 16, 1, enabled=True) is not None
