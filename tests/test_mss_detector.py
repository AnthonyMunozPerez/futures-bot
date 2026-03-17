"""Tests for MSS (Market Structure Shift) detector."""

import pandas as pd
import pytest

from src.strategy.mss_detector import check_mss
from src.strategy.models import Bias, MSSEvent, SwingPoint, SwingType


def _ts(i: int = 0) -> pd.Timestamp:
    return pd.Timestamp("2026-01-15 10:00") + pd.Timedelta(minutes=i)


class TestCheckMSS:

    def test_bullish_mss_after_sweep(self):
        """Close above recent swing high → bullish MSS."""
        swings = [
            SwingPoint(21000.0, _ts(0), 10, SwingType.SWING_LOW),
            SwingPoint(21050.0, _ts(5), 15, SwingType.SWING_HIGH),
            SwingPoint(21020.0, _ts(10), 20, SwingType.SWING_LOW),
        ]
        # Bar closes above 21050 (recent swing high)
        result = check_mss(21060.0, 25, _ts(25), Bias.BULLISH, swings)
        assert result is not None
        assert result.bias == Bias.BULLISH
        assert result.break_price == 21050.0
        assert result.broken_swing.price == 21050.0

    def test_bearish_mss_after_sweep(self):
        """Close below recent swing low → bearish MSS."""
        swings = [
            SwingPoint(21050.0, _ts(0), 10, SwingType.SWING_HIGH),
            SwingPoint(21000.0, _ts(5), 15, SwingType.SWING_LOW),
            SwingPoint(21030.0, _ts(10), 20, SwingType.SWING_HIGH),
        ]
        # Bar closes below 21000 (recent swing low)
        result = check_mss(20990.0, 25, _ts(25), Bias.BEARISH, swings)
        assert result is not None
        assert result.bias == Bias.BEARISH
        assert result.break_price == 21000.0

    def test_no_mss_without_break(self):
        """Close doesn't exceed swing → no MSS."""
        swings = [
            SwingPoint(21050.0, _ts(0), 10, SwingType.SWING_HIGH),
        ]
        result = check_mss(21040.0, 25, _ts(25), Bias.BULLISH, swings)
        assert result is None

    def test_no_mss_with_none_bias(self):
        """No MSS possible with NONE bias."""
        swings = [
            SwingPoint(21050.0, _ts(0), 10, SwingType.SWING_HIGH),
        ]
        result = check_mss(21060.0, 25, _ts(25), Bias.NONE, swings)
        assert result is None

    def test_no_mss_with_empty_swings(self):
        """No MSS when no swings detected."""
        result = check_mss(21060.0, 25, _ts(25), Bias.BULLISH, [])
        assert result is None

    def test_no_mss_wrong_swing_type(self):
        """Bullish bias needs swing high; only swing lows available → no MSS."""
        swings = [
            SwingPoint(21000.0, _ts(0), 10, SwingType.SWING_LOW),
            SwingPoint(20990.0, _ts(5), 15, SwingType.SWING_LOW),
        ]
        result = check_mss(21060.0, 25, _ts(25), Bias.BULLISH, swings)
        assert result is None
