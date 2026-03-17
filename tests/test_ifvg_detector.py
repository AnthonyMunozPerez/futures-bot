"""Tests for IFVG detection and body ratio filtering."""

import pytest

from src.strategy.fvg_detector import check_body_ratio, check_ifvg
from src.strategy.models import Bias, IFVGZone


class TestBodyRatio:

    def test_high_body_ratio_passes(self):
        """90%+ body ratio passes the filter."""
        # Body = 9, Range = 10 → ratio = 0.90
        passes, ratio = check_body_ratio(100.0, 109.0, 110.0, 100.0, min_ratio=0.90)
        assert passes is True
        assert abs(ratio - 0.9) < 0.01

    def test_low_body_ratio_fails(self):
        """Low body ratio (wicky candle) fails the filter."""
        # Body = 2, Range = 10 → ratio = 0.20
        passes, ratio = check_body_ratio(105.0, 107.0, 110.0, 100.0, min_ratio=0.90)
        assert passes is False
        assert abs(ratio - 0.2) < 0.01

    def test_doji_fails(self):
        """Zero-range candle returns False."""
        passes, ratio = check_body_ratio(100.0, 100.0, 100.0, 100.0)
        assert passes is False
        assert ratio == 0.0

    def test_exact_threshold(self):
        """Body ratio exactly at threshold passes."""
        # Body = 9, Range = 10 → 0.90 exactly
        passes, ratio = check_body_ratio(100.0, 109.0, 110.0, 100.0, min_ratio=0.90)
        assert passes is True

    def test_bearish_candle_body_ratio(self):
        """Bearish candle body ratio calculated correctly."""
        # O=109, C=100, H=110, L=100 → Body=9, Range=10 → 0.90
        passes, ratio = check_body_ratio(109.0, 100.0, 110.0, 100.0, min_ratio=0.90)
        assert passes is True
        assert abs(ratio - 0.9) < 0.01


class TestCheckIFVG:

    def _make_bearish_fvg(self) -> dict:
        return {
            "type": "bearish",
            "top": 21050.0,
            "bottom": 21000.0,
            "midpoint": 21025.0,
            "gap_size": 50.0,
            "formation_bar": 10,
            "body_ratio": 0.95,
        }

    def _make_bullish_fvg(self) -> dict:
        return {
            "type": "bullish",
            "top": 21050.0,
            "bottom": 21000.0,
            "midpoint": 21025.0,
            "gap_size": 50.0,
            "formation_bar": 10,
            "body_ratio": 0.95,
        }

    def test_bullish_ifvg_detected(self):
        """Bearish FVG broken upward with bullish bias → bullish IFVG."""
        fvg = self._make_bearish_fvg()
        # Close above FVG top (21050)
        result = check_ifvg(fvg, 21060.0, 20, Bias.BULLISH)
        assert result is not None
        assert result.entry_type == "bullish_ifvg"
        assert result.top == 21050.0
        assert result.bottom == 21000.0

    def test_bearish_ifvg_detected(self):
        """Bullish FVG broken downward with bearish bias → bearish IFVG."""
        fvg = self._make_bullish_fvg()
        # Close below FVG bottom (21000)
        result = check_ifvg(fvg, 20990.0, 20, Bias.BEARISH)
        assert result is not None
        assert result.entry_type == "bearish_ifvg"

    def test_wick_through_no_close_no_ifvg(self):
        """Close inside FVG (wick went through but close didn't) → no IFVG."""
        fvg = self._make_bearish_fvg()
        # Close at 21030 (inside the FVG, not above top)
        result = check_ifvg(fvg, 21030.0, 20, Bias.BULLISH)
        assert result is None

    def test_wrong_bias_no_ifvg(self):
        """Bearish FVG + BEARISH bias → no IFVG (wrong combination)."""
        fvg = self._make_bearish_fvg()
        result = check_ifvg(fvg, 21060.0, 20, Bias.BEARISH)
        assert result is None

    def test_none_bias_no_ifvg(self):
        """NONE bias → no IFVG."""
        fvg = self._make_bearish_fvg()
        result = check_ifvg(fvg, 21060.0, 20, Bias.NONE)
        assert result is None

    def test_bullish_fvg_not_broken_downward(self):
        """Bullish FVG where close is above bottom → not broken → no IFVG."""
        fvg = self._make_bullish_fvg()
        result = check_ifvg(fvg, 21010.0, 20, Bias.BEARISH)
        assert result is None
