"""Tests for session level detection — Asia/London H/L extraction."""

import pandas as pd
import pytest

from src.strategy.session_levels import compute_session_levels
from src.strategy.models import DOLSide


def _make_session_data(
    start: str = "2026-01-14 18:00",
    periods: int = 200,
    freq: str = "5min",
    base_price: float = 21000.0,
) -> pd.DataFrame:
    """Create OHLCV data spanning a full trading session.

    Starts at 18:00 ET (Asia open) and runs through next day's NY session.
    Uses UTC timestamps internally (as real data would).
    """
    # Create timestamps in ET, then convert to UTC
    from zoneinfo import ZoneInfo
    ET = ZoneInfo("US/Eastern")

    et_index = pd.date_range(start, periods=periods, freq=freq, tz=ET)
    utc_index = et_index.tz_convert("UTC").tz_localize(None)

    import numpy as np
    np.random.seed(42)

    prices = [base_price]
    for _ in range(periods - 1):
        prices.append(prices[-1] + np.random.uniform(-5, 5))

    data = []
    for i, p in enumerate(prices):
        o = p
        c = p + np.random.uniform(-3, 3)
        h = max(o, c) + np.random.uniform(0, 2)
        l = min(o, c) - np.random.uniform(0, 2)
        data.append({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1000})

    return pd.DataFrame(data, index=utc_index)


class TestSessionLevels:

    def test_asia_high_low_extracted(self):
        """Asia session (18:00-03:00 ET) high and low are detected."""
        data = _make_session_data()
        levels = compute_session_levels(data)

        # Should have at least one trading date
        assert len(levels) >= 1

        # Check first date has asia levels
        first_date = sorted(levels.keys())[0]
        asia_levels = [l for l in levels[first_date] if l.session_name == "asia"]
        assert len(asia_levels) == 2

        asia_high = [l for l in asia_levels if l.side == DOLSide.UPSIDE]
        asia_low = [l for l in asia_levels if l.side == DOLSide.DOWNSIDE]
        assert len(asia_high) == 1
        assert len(asia_low) == 1
        assert asia_high[0].price > asia_low[0].price

    def test_london_high_low_extracted(self):
        """London session (03:00-09:30 ET) high and low are detected."""
        data = _make_session_data(periods=400)  # need more bars to reach London
        levels = compute_session_levels(data)

        has_london = False
        for date_str, date_levels in levels.items():
            london_levels = [l for l in date_levels if l.session_name == "london"]
            if len(london_levels) == 2:
                has_london = True
                london_high = [l for l in london_levels if l.side == DOLSide.UPSIDE][0]
                london_low = [l for l in london_levels if l.side == DOLSide.DOWNSIDE][0]
                assert london_high.price > london_low.price
                break

        assert has_london, "Expected at least one trading date with London session levels"

    def test_multi_day_data(self):
        """Multiple trading dates produce separate level sets."""
        # 3 days of data
        data = _make_session_data(periods=3000)
        levels = compute_session_levels(data)

        assert len(levels) >= 2, f"Expected multiple dates, got {len(levels)}"

    def test_empty_data(self):
        """Empty DataFrame returns empty dict."""
        data = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        data.index = pd.DatetimeIndex([], name="timestamp")
        levels = compute_session_levels(data)
        assert levels == {}

    def test_date_string_format(self):
        """Trading date keys are in YYYY-MM-DD format."""
        data = _make_session_data()
        levels = compute_session_levels(data)

        for date_str in levels.keys():
            # Should be parseable as a date
            pd.Timestamp(date_str)
            assert len(date_str) == 10  # YYYY-MM-DD

    def test_session_levels_have_correct_date(self):
        """Session levels reference the correct trading date."""
        data = _make_session_data()
        levels = compute_session_levels(data)

        for date_str, date_levels in levels.items():
            for level in date_levels:
                assert level.date_str == date_str
