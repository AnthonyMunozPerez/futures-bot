"""Tests for DOL manager — level building, sweep detection, bias logic."""

import pandas as pd
import pytest

from src.strategy.dol_manager import (
    build_dol_levels, check_sweep, confirm_sweep, determine_bias,
    check_both_sides_swept, get_target_levels,
)
from src.strategy.models import (
    Bias, DOLLevel, DOLSide, SessionLevel, SweepEvent, SwingPoint,
    SwingType, StructureType,
)


def _make_session_levels() -> list[SessionLevel]:
    """Create basic Asia + London session levels."""
    ts = pd.Timestamp("2026-01-15 05:00")
    return [
        SessionLevel("asia", DOLSide.UPSIDE, 21100.0, ts, "2026-01-15"),
        SessionLevel("asia", DOLSide.DOWNSIDE, 20900.0, ts, "2026-01-15"),
        SessionLevel("london", DOLSide.UPSIDE, 21080.0, ts, "2026-01-15"),
        SessionLevel("london", DOLSide.DOWNSIDE, 20920.0, ts, "2026-01-15"),
    ]


def _make_swing_points() -> list[SwingPoint]:
    """Create classified swing points."""
    ts = pd.Timestamp("2026-01-15 08:00")
    return [
        SwingPoint(21050.0, ts, 10, SwingType.SWING_HIGH, StructureType.HH),
        SwingPoint(20950.0, ts, 12, SwingType.SWING_LOW, StructureType.HL),
    ]


class TestBuildDOLLevels:

    def test_builds_from_session_levels(self):
        levels = build_dol_levels(_make_session_levels(), [], include_swing_dol=False)
        assert len(levels) == 4
        upside = [l for l in levels if l.side == DOLSide.UPSIDE]
        downside = [l for l in levels if l.side == DOLSide.DOWNSIDE]
        assert len(upside) == 2
        assert len(downside) == 2

    def test_builds_from_sessions_and_swings(self):
        levels = build_dol_levels(_make_session_levels(), _make_swing_points())
        assert len(levels) == 6  # 4 session + 2 swing

    def test_swing_without_structure_excluded(self):
        sp = [SwingPoint(21000.0, pd.Timestamp("2026-01-15"), 5, SwingType.SWING_HIGH, None)]
        levels = build_dol_levels([], sp)
        assert len(levels) == 0


class TestCheckSweep:

    def test_downside_sweep(self):
        levels = [DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside")]
        ts = pd.Timestamp("2026-01-15 10:00")
        result = check_sweep(levels, 21000.0, 20895.0, 50, ts)
        assert result is not None
        assert result.level.price == 20900.0
        assert result.sweep_bar == 50
        assert levels[0].swept is True

    def test_upside_sweep(self):
        levels = [DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside")]
        ts = pd.Timestamp("2026-01-15 10:00")
        result = check_sweep(levels, 21105.0, 21050.0, 50, ts)
        assert result is not None
        assert result.level.price == 21100.0

    def test_no_sweep_when_price_doesnt_reach(self):
        levels = [DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside")]
        result = check_sweep(levels, 21000.0, 20910.0, 50)
        assert result is None
        assert levels[0].swept is False

    def test_already_swept_level_skipped(self):
        levels = [DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=True)]
        result = check_sweep(levels, 21000.0, 20895.0, 50)
        assert result is None


class TestConfirmSweep:

    def test_confirmed_downside_sweep(self):
        """Downside sweep confirmed when bar closes ABOVE the level (rejection)."""
        level = DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=True)
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15 10:00"))

        # Bar 51: close=20910 > level=20900 → rejection confirmed
        result = confirm_sweep(sweep, 20920.0, 20890.0, 20910.0, 51)
        assert result is True
        assert sweep.confirmed is True

    def test_not_confirmed_too_soon(self):
        level = DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=True)
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))

        # Same bar as sweep
        result = confirm_sweep(sweep, 20910.0, 20890.0, 20910.0, 50)
        assert result is False

    def test_confirmed_upside_sweep(self):
        """Upside sweep confirmed when bar closes BELOW the level (rejection)."""
        level = DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside", swept=True)
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))

        # Bar 51: close=21090 < level=21100 → rejection confirmed
        result = confirm_sweep(sweep, 21110.0, 21080.0, 21090.0, 51)
        assert result is True

    def test_downside_sweep_not_confirmed_close_below(self):
        """Downside sweep NOT confirmed when close stays below level (continuation, not rejection)."""
        level = DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=True)
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))

        # Bar 51: close=20895 < level=20900 → still below, not rejected
        result = confirm_sweep(sweep, 20910.0, 20890.0, 20895.0, 51)
        assert result is False
        assert sweep.confirmed is False

    def test_upside_sweep_not_confirmed_close_above(self):
        """Upside sweep NOT confirmed when close stays above level (continuation, not rejection)."""
        level = DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside", swept=True)
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))

        # Bar 51: close=21105 > level=21100 → still above, not rejected
        result = confirm_sweep(sweep, 21110.0, 21090.0, 21105.0, 51)
        assert result is False
        assert sweep.confirmed is False


class TestDetermineBias:

    def test_downside_swept_is_bullish(self):
        level = DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside")
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))
        assert determine_bias(sweep) == Bias.BULLISH

    def test_upside_swept_is_bearish(self):
        level = DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside")
        sweep = SweepEvent(level=level, sweep_bar=50, sweep_timestamp=pd.Timestamp("2026-01-15"))
        assert determine_bias(sweep) == Bias.BEARISH


class TestBothSidesSwept:

    def test_both_sides_swept(self):
        levels = [
            DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside", swept=True),
            DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=True),
        ]
        assert check_both_sides_swept(levels) is True

    def test_only_one_side_swept(self):
        levels = [
            DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside", swept=True),
            DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=False),
        ]
        assert check_both_sides_swept(levels) is False

    def test_neither_side_swept(self):
        levels = [
            DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside", swept=False),
            DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside", swept=False),
        ]
        assert check_both_sides_swept(levels) is False


class TestGetTargetLevels:

    def test_bullish_targets_above_entry(self):
        levels = [
            DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside"),
            DOLLevel(21200.0, DOLSide.UPSIDE, "london_upside"),
            DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside"),
            DOLLevel(20950.0, DOLSide.UPSIDE, "swing_hh"),  # below entry
        ]
        targets = get_target_levels(Bias.BULLISH, levels, 21000.0)
        assert len(targets) == 2
        assert targets[0].price == 21100.0  # closest
        assert targets[1].price == 21200.0

    def test_bearish_targets_below_entry(self):
        levels = [
            DOLLevel(21100.0, DOLSide.UPSIDE, "asia_upside"),
            DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside"),
            DOLLevel(20800.0, DOLSide.DOWNSIDE, "london_downside"),
            DOLLevel(21050.0, DOLSide.DOWNSIDE, "swing_ll"),  # above entry
        ]
        targets = get_target_levels(Bias.BEARISH, levels, 21000.0)
        assert len(targets) == 2
        assert targets[0].price == 20900.0  # closest
        assert targets[1].price == 20800.0

    def test_no_targets_returns_empty(self):
        levels = [DOLLevel(20900.0, DOLSide.DOWNSIDE, "asia_downside")]
        targets = get_target_levels(Bias.BULLISH, levels, 21000.0)
        assert targets == []
