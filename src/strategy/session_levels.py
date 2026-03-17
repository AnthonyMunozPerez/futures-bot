"""Session level detection — Asia and London highs/lows.

Pre-computes Asia session (18:00-03:00 ET) and London session
(03:00-09:30 ET) highs and lows for each trading date. These
serve as Draw On Liquidity (DOL) levels for the Blastoise strategy.
"""

from datetime import time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from src.strategy.models import DOLSide, SessionLevel


ET = ZoneInfo("US/Eastern")


def get_trading_date(timestamp: pd.Timestamp) -> str:
    """Return the trading date string for a given timestamp.

    Trading day starts at 18:00 ET. Bars at or after 18:00 ET belong
    to the NEXT calendar day's trading session.

    Args:
        timestamp: Bar timestamp (UTC or naive-treated-as-UTC).

    Returns:
        Trading date string, e.g. "2026-01-15".
    """
    if timestamp.tzinfo is None:
        et_ts = timestamp.tz_localize("UTC").tz_convert(ET)
    else:
        et_ts = timestamp.tz_convert(ET)
    if et_ts.time() >= time(18, 0):
        return str((et_ts + timedelta(days=1)).date())
    return str(et_ts.date())

# Default session windows (in ET)
ASIA_START = time(18, 0)   # 6:00 PM ET (previous calendar day)
ASIA_END = time(3, 0)      # 3:00 AM ET
LONDON_START = time(3, 0)  # 3:00 AM ET
LONDON_END = time(9, 30)   # 9:30 AM ET


def compute_session_levels(
    data: pd.DataFrame,
    asia_start: time = ASIA_START,
    asia_end: time = ASIA_END,
    london_start: time = LONDON_START,
    london_end: time = LONDON_END,
) -> dict[str, list[SessionLevel]]:
    """Compute Asia and London H/L for every trading date in the data.

    A "trading date" starts at 18:00 ET the previous calendar day and
    runs through 16:00 ET the next day. So bars from Monday 18:00 to
    Tuesday 16:00 belong to Tuesday's trading date.

    Args:
        data: OHLCV DataFrame with DatetimeIndex (UTC or naive).
        asia_start/end: Session time boundaries in ET.
        london_start/end: Session time boundaries in ET.

    Returns:
        dict mapping date string (e.g. "2026-01-15") to list of SessionLevel objects.
    """
    if data.empty:
        return {}

    # Convert index to ET
    idx = data.index
    if idx.tz is None:
        et_index = idx.tz_localize("UTC").tz_convert(ET)
    else:
        et_index = idx.tz_convert(ET)

    # Assign each bar to a trading date
    # Trading date = if time >= 18:00, it belongs to NEXT calendar day's session
    trading_dates = []
    for ts in et_index:
        if ts.time() >= time(18, 0):
            td = (ts + timedelta(days=1)).date()
        else:
            td = ts.date()
        trading_dates.append(str(td))

    data_with_td = data.copy()
    data_with_td["_et_time"] = [ts.time() for ts in et_index]
    data_with_td["_et_ts"] = et_index
    data_with_td["_trading_date"] = trading_dates

    result: dict[str, list[SessionLevel]] = {}

    for td, group in data_with_td.groupby("_trading_date"):
        levels: list[SessionLevel] = []

        # Asia session: 18:00 - 03:00 (crosses midnight)
        asia_mask = (group["_et_time"] >= asia_start) | (group["_et_time"] < asia_end)
        asia_bars = group[asia_mask]

        if not asia_bars.empty:
            asia_high_idx = asia_bars["High"].idxmax()
            asia_low_idx = asia_bars["Low"].idxmin()
            levels.append(SessionLevel(
                session_name="asia",
                side=DOLSide.UPSIDE,
                price=asia_bars.loc[asia_high_idx, "High"],
                timestamp=asia_high_idx,
                date_str=td,
            ))
            levels.append(SessionLevel(
                session_name="asia",
                side=DOLSide.DOWNSIDE,
                price=asia_bars.loc[asia_low_idx, "Low"],
                timestamp=asia_low_idx,
                date_str=td,
            ))

        # London session: 03:00 - 09:30
        london_mask = (group["_et_time"] >= london_start) & (group["_et_time"] < london_end)
        london_bars = group[london_mask]

        if not london_bars.empty:
            london_high_idx = london_bars["High"].idxmax()
            london_low_idx = london_bars["Low"].idxmin()
            levels.append(SessionLevel(
                session_name="london",
                side=DOLSide.UPSIDE,
                price=london_bars.loc[london_high_idx, "High"],
                timestamp=london_high_idx,
                date_str=td,
            ))
            levels.append(SessionLevel(
                session_name="london",
                side=DOLSide.DOWNSIDE,
                price=london_bars.loc[london_low_idx, "Low"],
                timestamp=london_low_idx,
                date_str=td,
            ))

        if levels:
            result[td] = levels

    return result
