"""Tests for swing detector — pivot detection and structure classification."""

import numpy as np
import pandas as pd
import pytest

from src.strategy.swing_detector import detect_swing, classify_structure, get_trend
from src.strategy.models import Bias, SwingType, StructureType, SwingPoint


def _make_timestamps(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-02 09:30", periods=n, freq="1min")


class TestDetectSwing:

    def test_detects_swing_high(self):
        """Bar with highest high in lookback window is a swing high."""
        #                  0     1     2     3     4
        highs = np.array([100., 102., 105., 103., 101.])
        lows = np.array([ 98.,  99., 101., 100.,  99.])
        ts = _make_timestamps(5)

        # At bar i=4, pivot_bar = 4 - 2 = 2. Window [0..4].
        result = detect_swing(highs, lows, 4, ts, lookback=2)
        assert result is not None
        assert result.swing_type == SwingType.SWING_HIGH
        assert result.price == 105.0
        assert result.bar_index == 2

    def test_detects_swing_low(self):
        """Bar with lowest low in lookback window is a swing low."""
        highs = np.array([105., 103., 101., 102., 104.])
        lows = np.array([102., 100.,  97.,  99., 101.])
        ts = _make_timestamps(5)

        result = detect_swing(highs, lows, 4, ts, lookback=2)
        assert result is not None
        assert result.swing_type == SwingType.SWING_LOW
        assert result.price == 97.0
        assert result.bar_index == 2

    def test_no_swing_in_flat_market(self):
        """Equal highs/lows don't produce swings."""
        highs = np.array([100., 100., 100., 100., 100.])
        lows = np.array([ 99.,  99.,  99.,  99.,  99.])
        ts = _make_timestamps(5)

        result = detect_swing(highs, lows, 4, ts, lookback=2)
        assert result is None

    def test_not_enough_bars(self):
        """Returns None when pivot_bar < lookback."""
        highs = np.array([100., 105., 103.])
        lows = np.array([ 98., 101., 100.])
        ts = _make_timestamps(3)

        # i=2, lookback=2 → pivot_bar = 0, but 0 < 2 → None
        result = detect_swing(highs, lows, 2, ts, lookback=2)
        assert result is None

    def test_lookback_parameter(self):
        """Larger lookback requires wider dominance."""
        # With lookback=3, pivot needs to be highest in 7-bar window
        highs = np.array([100., 101., 102., 110., 103., 102., 101.])
        lows = np.array([ 98.,  99., 100., 107., 101., 100.,  99.])
        ts = _make_timestamps(7)

        result = detect_swing(highs, lows, 6, ts, lookback=3)
        assert result is not None
        assert result.swing_type == SwingType.SWING_HIGH
        assert result.bar_index == 3

    def test_swing_high_preferred_over_low(self):
        """If both qualify (extremely rare), swing high is preferred."""
        # Construct a case where one bar is both highest high and lowest low
        highs = np.array([100., 99., 110., 99., 100.])
        lows = np.array([99.,  98.,  90., 98.,  99.])
        ts = _make_timestamps(5)

        result = detect_swing(highs, lows, 4, ts, lookback=2)
        assert result is not None
        assert result.swing_type == SwingType.SWING_HIGH


class TestClassifyStructure:

    def test_hh_hl_classification(self):
        """Rising swings: HH for highs, HL for lows."""
        ts = _make_timestamps(10)
        swings = [
            SwingPoint(price=100, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=95,  timestamp=ts[1], bar_index=1, swing_type=SwingType.SWING_LOW),
            SwingPoint(price=105, timestamp=ts[2], bar_index=2, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=98,  timestamp=ts[3], bar_index=3, swing_type=SwingType.SWING_LOW),
        ]
        result = classify_structure(swings)
        assert result[0].structure is None  # first high, no comparison
        assert result[1].structure is None  # first low, no comparison
        assert result[2].structure == StructureType.HH
        assert result[3].structure == StructureType.HL

    def test_lh_ll_classification(self):
        """Falling swings: LH for highs, LL for lows."""
        ts = _make_timestamps(10)
        swings = [
            SwingPoint(price=110, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=100, timestamp=ts[1], bar_index=1, swing_type=SwingType.SWING_LOW),
            SwingPoint(price=105, timestamp=ts[2], bar_index=2, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=95,  timestamp=ts[3], bar_index=3, swing_type=SwingType.SWING_LOW),
        ]
        result = classify_structure(swings)
        assert result[2].structure == StructureType.LH
        assert result[3].structure == StructureType.LL


class TestGetTrend:

    def test_bullish_trend(self):
        ts = _make_timestamps(10)
        swings = classify_structure([
            SwingPoint(price=100, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=95,  timestamp=ts[1], bar_index=1, swing_type=SwingType.SWING_LOW),
            SwingPoint(price=105, timestamp=ts[2], bar_index=2, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=98,  timestamp=ts[3], bar_index=3, swing_type=SwingType.SWING_LOW),
        ])
        assert get_trend(swings) == Bias.BULLISH

    def test_bearish_trend(self):
        ts = _make_timestamps(10)
        swings = classify_structure([
            SwingPoint(price=110, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=100, timestamp=ts[1], bar_index=1, swing_type=SwingType.SWING_LOW),
            SwingPoint(price=105, timestamp=ts[2], bar_index=2, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=95,  timestamp=ts[3], bar_index=3, swing_type=SwingType.SWING_LOW),
        ])
        assert get_trend(swings) == Bias.BEARISH

    def test_no_trend_with_empty_swings(self):
        assert get_trend([]) == Bias.NONE

    def test_no_trend_with_single_swing(self):
        ts = _make_timestamps(1)
        swings = [SwingPoint(price=100, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH)]
        assert get_trend(swings) == Bias.NONE

    def test_mixed_structure_no_trend(self):
        """HH + LL = mixed = NONE."""
        ts = _make_timestamps(10)
        swings = classify_structure([
            SwingPoint(price=100, timestamp=ts[0], bar_index=0, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=95,  timestamp=ts[1], bar_index=1, swing_type=SwingType.SWING_LOW),
            SwingPoint(price=105, timestamp=ts[2], bar_index=2, swing_type=SwingType.SWING_HIGH),
            SwingPoint(price=90,  timestamp=ts[3], bar_index=3, swing_type=SwingType.SWING_LOW),
        ])
        # HH + LL = mixed
        assert get_trend(swings) == Bias.NONE
