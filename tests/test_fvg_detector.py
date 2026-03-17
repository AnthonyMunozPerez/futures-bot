"""Tests for FVG detection logic."""

import pandas as pd
import numpy as np
import pytest

from src.strategy.fvg_detector import detect_fvgs, update_fvg_fill_status, get_active_fvgs


def _make_ohlcv(candles: list[tuple]) -> pd.DataFrame:
    """Helper: create OHLCV DataFrame from list of (O, H, L, C) tuples."""
    data = pd.DataFrame(candles, columns=["Open", "High", "Low", "Close"])
    data["Volume"] = 1000
    data.index = pd.date_range("2026-01-01 09:30", periods=len(candles), freq="5min")
    return data


class TestBullishFVG:
    def test_detects_bullish_fvg(self):
        """Bullish FVG: candle 1 high < candle 3 low (gap up)."""
        candles = [
            (100, 105, 98, 103),   # Candle 1: high = 105
            (104, 115, 103, 114),  # Candle 2: big green candle
            (114, 120, 108, 118),  # Candle 3: low = 108 > 105 = gap!
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)

        assert len(fvgs) == 1
        assert fvgs.iloc[0]["type"] == "bullish"
        assert fvgs.iloc[0]["bottom"] == 105  # Candle 1 high
        assert fvgs.iloc[0]["top"] == 108     # Candle 3 low
        assert fvgs.iloc[0]["gap_size"] == 3

    def test_no_bullish_fvg_when_no_gap(self):
        """No FVG when candle 3 low overlaps candle 1 high."""
        candles = [
            (100, 105, 98, 103),
            (104, 110, 103, 109),
            (109, 112, 104, 111),  # Low 104 < 105 = no gap
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)
        bullish = fvgs[fvgs["type"] == "bullish"] if not fvgs.empty else fvgs
        assert len(bullish) == 0

    def test_min_gap_size_filter(self):
        """FVGs below minimum gap size are filtered out."""
        candles = [
            (100, 105, 98, 103),
            (104, 115, 103, 114),
            (114, 120, 106, 118),  # gap = 106 - 105 = 1 point
        ]
        data = _make_ohlcv(candles)

        fvgs_no_filter = detect_fvgs(data, min_gap_size=0)
        assert len(fvgs_no_filter) == 1

        fvgs_filtered = detect_fvgs(data, min_gap_size=5)
        assert len(fvgs_filtered) == 0


class TestBearishFVG:
    def test_detects_bearish_fvg(self):
        """Bearish FVG: candle 1 low > candle 3 high (gap down)."""
        candles = [
            (110, 115, 108, 112),  # Candle 1: low = 108
            (107, 108, 95, 96),    # Candle 2: big red candle
            (96, 105, 93, 100),    # Candle 3: high = 105 < 108 = gap!
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)

        assert len(fvgs) == 1
        assert fvgs.iloc[0]["type"] == "bearish"
        assert fvgs.iloc[0]["top"] == 108     # Candle 1 low
        assert fvgs.iloc[0]["bottom"] == 105  # Candle 3 high
        assert fvgs.iloc[0]["gap_size"] == 3

    def test_no_bearish_fvg_when_overlap(self):
        """No bearish FVG when candle 3 high >= candle 1 low."""
        candles = [
            (110, 115, 108, 112),
            (107, 108, 100, 101),
            (101, 109, 98, 105),  # High 109 > 108 = no gap
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)
        bearish = fvgs[fvgs["type"] == "bearish"] if not fvgs.empty else fvgs
        assert len(bearish) == 0


class TestMultipleFVGs:
    def test_detects_multiple_fvgs(self):
        """Detects FVGs across a longer series."""
        candles = [
            (100, 105, 98, 103),   # C1
            (104, 115, 103, 114),  # C2 - big move up
            (114, 120, 108, 118),  # C3 - bullish FVG (108 > 105)
            (118, 122, 116, 120),  # C4
            (119, 120, 110, 111),  # C5 - big move down
            (111, 114, 108, 109),  # C6 - bearish FVG if C4 low > C6 high: 116 > 114 = yes!
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)

        bullish = fvgs[fvgs["type"] == "bullish"]
        bearish = fvgs[fvgs["type"] == "bearish"]

        assert len(bullish) >= 1
        assert len(bearish) >= 1


class TestFVGFillStatus:
    def test_bullish_fvg_gets_filled(self):
        """Bullish FVG marked as filled when price drops below bottom."""
        candles = [
            (100, 105, 98, 103),
            (104, 115, 103, 114),
            (114, 120, 108, 118),  # Bullish FVG: bottom=105, top=108
            (117, 119, 110, 118),  # Low=110, overlaps prev high=120, no new FVG
            (117, 118, 103, 104),  # Price drops below 105 → filled!
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)
        fvgs = update_fvg_fill_status(fvgs, data)

        bullish = fvgs[fvgs["type"] == "bullish"]
        assert len(bullish) >= 1
        assert bullish.iloc[0]["filled"] == True

    def test_unfilled_fvg_stays_active(self):
        """FVG not filled if price doesn't reach the zone."""
        candles = [
            (100, 105, 98, 103),
            (104, 115, 103, 114),
            (114, 120, 108, 118),  # Bullish FVG: bottom=105
            (118, 122, 112, 120),  # Low=112, overlaps prev high=120, no new FVG
            (120, 125, 115, 124),  # Price stays above 105
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)
        fvgs = update_fvg_fill_status(fvgs, data)

        bullish = fvgs[fvgs["type"] == "bullish"]
        assert len(bullish) >= 1
        assert bullish.iloc[0]["filled"] == False


class TestEdgeCases:
    def test_insufficient_data(self):
        """Less than 3 candles returns empty."""
        data = _make_ohlcv([(100, 105, 98, 103), (104, 110, 103, 109)])
        fvgs = detect_fvgs(data)
        assert len(fvgs) == 0

    def test_empty_data(self):
        data = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        fvgs = detect_fvgs(data)
        assert len(fvgs) == 0

    def test_get_active_fvgs_filters_filled(self):
        candles = [
            (100, 105, 98, 103),
            (104, 115, 103, 114),
            (114, 120, 108, 118),
            (118, 119, 117, 118),
            (117, 118, 103, 104),
        ]
        data = _make_ohlcv(candles)
        fvgs = detect_fvgs(data)
        fvgs = update_fvg_fill_status(fvgs, data)

        active = get_active_fvgs(fvgs, unfilled_only=True)
        assert len(active) == 0  # The one FVG was filled
