"""Trade filters — session time, volume, and other pre-conditions.

Filters determine whether a signal should be considered valid
based on conditions beyond the FVG pattern itself.
"""

from datetime import time
from zoneinfo import ZoneInfo

import pandas as pd


def is_in_session(
    timestamp: pd.Timestamp,
    sessions: list[dict] | None = None,
) -> bool:
    """Check if a timestamp falls within any active trading session.

    Args:
        timestamp: The candle timestamp to check.
        sessions: List of session dicts with keys: name, start, end, timezone.
                  If None or empty, returns True (no filter applied).
    """
    if not sessions:
        return True

    for session in sessions:
        tz = ZoneInfo(session["timezone"])
        local_time = timestamp.tz_localize("UTC").astimezone(tz) if timestamp.tzinfo is None else timestamp.astimezone(tz)

        start = time.fromisoformat(session["start"])
        end = time.fromisoformat(session["end"])
        t = local_time.time()

        # Handle sessions that don't cross midnight
        if start <= end:
            if start <= t <= end:
                return True
        else:
            # Crosses midnight (e.g., 18:00 - 05:00)
            if t >= start or t <= end:
                return True

    return False


def passes_volume_filter(
    data: pd.DataFrame,
    index: int,
    min_volume: int = 0,
    lookback: int = 1,
) -> bool:
    """Check if volume at the given index meets the minimum threshold.

    Args:
        data: OHLCV DataFrame.
        index: Position index to check.
        min_volume: Minimum volume required. 0 = no filter.
        lookback: Number of bars to average for volume check.
    """
    if min_volume <= 0:
        return True

    if "Volume" not in data.columns:
        return True

    start = max(0, index - lookback + 1)
    avg_volume = data["Volume"].iloc[start:index + 1].mean()
    return avg_volume >= min_volume


def check_max_trades(current_trade_count: int, max_trades_per_day: int) -> bool:
    """Check if we've exceeded the maximum trades per day."""
    return current_trade_count < max_trades_per_day


def is_in_ny_session(
    timestamp: pd.Timestamp,
    start: time = time(9, 30),
    end: time = time(16, 0),
    timezone: str = "US/Eastern",
) -> bool:
    """Check if timestamp falls within NY trading session (default 09:30-16:00 ET)."""
    tz = ZoneInfo(timezone)
    local = timestamp.tz_localize("UTC").astimezone(tz) if timestamp.tzinfo is None else timestamp.astimezone(tz)
    t = local.time()
    return start <= t < end


def is_premarket(
    timestamp: pd.Timestamp,
    ny_start: time = time(9, 30),
    timezone: str = "US/Eastern",
) -> bool:
    """Check if timestamp is before NY session open (before 09:30 ET)."""
    tz = ZoneInfo(timezone)
    local = timestamp.tz_localize("UTC").astimezone(tz) if timestamp.tzinfo is None else timestamp.astimezone(tz)
    t = local.time()
    return t < ny_start
