"""Fair Value Gap (FVG) detection.

An FVG is a 3-candle pattern where a gap exists between the wicks of
candle 1 and candle 3, meaning candle 2's body created an imbalance
that price didn't fully trade through.

Bullish FVG: Candle 1's high < Candle 3's low (gap up — unfilled buying)
Bearish FVG: Candle 1's low > Candle 3's high (gap down — unfilled selling)

IFVG (Inverted FVG): An FVG that price breaks through (not bounces off).
Used in Blastoise strategy as the entry mechanism after MSS.
"""

import pandas as pd
import numpy as np

from src.strategy.models import Bias, IFVGZone


def detect_fvgs(
    data: pd.DataFrame,
    min_gap_size: float = 0.0,
) -> pd.DataFrame:
    """Detect Fair Value Gaps in OHLCV data.

    Args:
        data: DataFrame with Open, High, Low, Close columns. DatetimeIndex.
        min_gap_size: Minimum gap size in price units to qualify as valid FVG.

    Returns:
        DataFrame with columns:
            - type: "bullish" or "bearish"
            - top: Upper boundary of the FVG zone
            - bottom: Lower boundary of the FVG zone
            - midpoint: Center of the FVG zone
            - gap_size: Size of the gap in price units
            - candle_index: Index (datetime) of the middle candle (candle 2)
            - formation_index: Integer position of candle 2 in the data
            - filled: Whether the FVG has been completely filled by subsequent price action
    """
    if len(data) < 3:
        return _empty_fvg_df()

    highs = data["High"].values
    lows = data["Low"].values
    indices = data.index

    fvgs = []

    for i in range(1, len(data) - 1):
        # Candle 1 = i-1, Candle 2 = i (middle), Candle 3 = i+1

        # Bullish FVG: Candle 1 high < Candle 3 low
        if lows[i + 1] > highs[i - 1]:
            gap_size = lows[i + 1] - highs[i - 1]
            if gap_size >= min_gap_size:
                fvgs.append({
                    "type": "bullish",
                    "top": lows[i + 1],
                    "bottom": highs[i - 1],
                    "midpoint": (lows[i + 1] + highs[i - 1]) / 2,
                    "gap_size": gap_size,
                    "candle_index": indices[i],
                    "formation_index": i,
                    "candle_2_high": highs[i],
                    "candle_2_low": lows[i],
                    "filled": False,
                })

        # Bearish FVG: Candle 1 low > Candle 3 high
        if highs[i + 1] < lows[i - 1]:
            gap_size = lows[i - 1] - highs[i + 1]
            if gap_size >= min_gap_size:
                fvgs.append({
                    "type": "bearish",
                    "top": lows[i - 1],
                    "bottom": highs[i + 1],
                    "midpoint": (lows[i - 1] + highs[i + 1]) / 2,
                    "gap_size": gap_size,
                    "candle_index": indices[i],
                    "formation_index": i,
                    "candle_2_high": highs[i],
                    "candle_2_low": lows[i],
                    "filled": False,
                })

    if not fvgs:
        return _empty_fvg_df()

    return pd.DataFrame(fvgs)


def update_fvg_fill_status(fvgs: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Update FVG fill status based on subsequent price action.

    An FVG is considered "filled" when price trades through the entire zone:
    - Bullish FVG filled when price drops below the bottom (candle 1 high)
    - Bearish FVG filled when price rises above the top (candle 1 low)
    """
    if fvgs.empty:
        return fvgs

    fvgs = fvgs.copy()

    for idx, fvg in fvgs.iterrows():
        # Only check candles after the FVG formed
        formation_pos = fvg["formation_index"]
        subsequent = data.iloc[formation_pos + 2:]  # After candle 3

        if subsequent.empty:
            continue

        if fvg["type"] == "bullish":
            # Filled if any subsequent candle CLOSES below the FVG bottom
            # (wick-through is noise; a close through = conviction)
            if (subsequent["Close"] <= fvg["bottom"]).any():
                fvgs.at[idx, "filled"] = True
        else:
            # Filled if any subsequent candle CLOSES above the FVG top
            if (subsequent["Close"] >= fvg["top"]).any():
                fvgs.at[idx, "filled"] = True

    return fvgs


def get_active_fvgs(fvgs: pd.DataFrame, unfilled_only: bool = True) -> pd.DataFrame:
    """Get FVGs that are still active (unfilled)."""
    if fvgs.empty:
        return fvgs
    if unfilled_only:
        return fvgs[~fvgs["filled"]].copy()
    return fvgs.copy()


def check_body_ratio(
    candle_open: float,
    candle_close: float,
    candle_high: float,
    candle_low: float,
    min_ratio: float = 0.90,
) -> tuple[bool, float]:
    """Check if candle 2's body ratio meets the minimum threshold.

    Body ratio = |close - open| / (high - low).
    High body ratio means the candle is mostly body (strong conviction).

    Args:
        candle_open/close/high/low: Candle 2 OHLC values.
        min_ratio: Minimum body-to-range ratio (default 0.90 for Blastoise).

    Returns:
        (passes, ratio) tuple.
    """
    candle_range = candle_high - candle_low
    if candle_range == 0:
        return False, 0.0
    body = abs(candle_close - candle_open)
    ratio = body / candle_range
    return ratio >= min_ratio, ratio


def check_ifvg(
    fvg: dict,
    bar_close: float,
    bar_index: int,
    bias: Bias,
) -> IFVGZone | None:
    """Check if an FVG has been broken through to create an IFVG.

    IFVG = Inverted FVG. Price breaks THROUGH the FVG (not bounces off it).
    This is the Blastoise entry mechanism after MSS.

    BULLISH bias: look for bearish FVGs broken upward (close > FVG top)
    BEARISH bias: look for bullish FVGs broken downward (close < FVG bottom)

    Args:
        fvg: FVG dict from active_fvgs pool.
        bar_close: Current bar's close price.
        bar_index: Current bar index.
        bias: Current directional bias.

    Returns:
        IFVGZone if IFVG detected, else None.
    """
    if bias == Bias.BULLISH and fvg["type"] == "bearish":
        # Bearish FVG broken upward → bullish IFVG
        if bar_close > fvg["top"]:
            return IFVGZone(
                fvg_type="bearish",
                entry_type="bullish_ifvg",
                top=fvg["top"],
                bottom=fvg["bottom"],
                body_ratio=fvg.get("body_ratio", 0.0),
                break_bar=bar_index,
                original_fvg=fvg,
            )

    elif bias == Bias.BEARISH and fvg["type"] == "bullish":
        # Bullish FVG broken downward → bearish IFVG
        if bar_close < fvg["bottom"]:
            return IFVGZone(
                fvg_type="bullish",
                entry_type="bearish_ifvg",
                top=fvg["top"],
                bottom=fvg["bottom"],
                body_ratio=fvg.get("body_ratio", 0.0),
                break_bar=bar_index,
                original_fvg=fvg,
            )

    return None


def _empty_fvg_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "type", "top", "bottom", "midpoint", "gap_size",
        "candle_index", "formation_index", "candle_2_high", "candle_2_low",
        "filled",
    ])
