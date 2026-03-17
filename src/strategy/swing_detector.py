"""Swing high/low detection and structure classification.

Detects swing highs/lows using N-bar pivot logic and classifies them
as HH/HL/LH/LL by comparing to previous swings of the same type.
"""

import numpy as np
import pandas as pd

from src.strategy.models import Bias, SwingType, StructureType, SwingPoint


def detect_swing(
    highs: np.ndarray,
    lows: np.ndarray,
    i: int,
    timestamps: pd.DatetimeIndex,
    lookback: int = 2,
) -> SwingPoint | None:
    """Check if bar at index `i` is a confirmed swing point.

    A swing high at bar `i` is confirmed at bar `i + lookback` — the bar
    must have the highest high within `lookback` bars on each side.
    Similarly for swing low. We check the bar at `i - lookback` to avoid
    lookahead (it's only confirmed now that we have enough right-side bars).

    Args:
        highs: Array of High prices.
        lows: Array of Low prices.
        i: Current bar index (the bar that just completed).
        timestamps: DatetimeIndex for timestamp lookup.
        lookback: N bars on each side for pivot detection.

    Returns:
        SwingPoint if a swing is confirmed at bar `i - lookback`, else None.
    """
    pivot_bar = i - lookback
    if pivot_bar < lookback:
        return None

    # Check swing high: bar at pivot_bar has highest high in window
    window_start = pivot_bar - lookback
    window_end = pivot_bar + lookback + 1  # exclusive
    if window_end > len(highs):
        return None

    is_swing_high = True
    is_swing_low = True

    pivot_high = highs[pivot_bar]
    pivot_low = lows[pivot_bar]

    for j in range(window_start, window_end):
        if j == pivot_bar:
            continue
        if highs[j] >= pivot_high:
            is_swing_high = False
        if lows[j] <= pivot_low:
            is_swing_low = False

    # Prefer swing high if both qualify (rare but possible)
    if is_swing_high:
        return SwingPoint(
            price=pivot_high,
            timestamp=timestamps[pivot_bar],
            bar_index=pivot_bar,
            swing_type=SwingType.SWING_HIGH,
        )
    if is_swing_low:
        return SwingPoint(
            price=pivot_low,
            timestamp=timestamps[pivot_bar],
            bar_index=pivot_bar,
            swing_type=SwingType.SWING_LOW,
        )

    return None


def classify_structure(swings: list[SwingPoint]) -> list[SwingPoint]:
    """Label swing points as HH/HL/LH/LL based on prior swings.

    Compares each swing high to the previous swing high, and each
    swing low to the previous swing low.

    Returns the same list with `.structure` populated.
    """
    last_high: SwingPoint | None = None
    last_low: SwingPoint | None = None

    for swing in swings:
        if swing.swing_type == SwingType.SWING_HIGH:
            if last_high is not None:
                if swing.price > last_high.price:
                    swing.structure = StructureType.HH
                else:
                    swing.structure = StructureType.LH
            last_high = swing
        elif swing.swing_type == SwingType.SWING_LOW:
            if last_low is not None:
                if swing.price < last_low.price:
                    swing.structure = StructureType.LL
                else:
                    swing.structure = StructureType.HL
            last_low = swing

    return swings


def get_trend(swings: list[SwingPoint]) -> Bias:
    """Determine trend from classified swing structure.

    BULLISH: most recent high is HH AND most recent low is HL.
    BEARISH: most recent high is LH AND most recent low is LL.
    Otherwise NONE.
    """
    recent_high_structure = None
    recent_low_structure = None

    for swing in reversed(swings):
        if swing.swing_type == SwingType.SWING_HIGH and recent_high_structure is None:
            recent_high_structure = swing.structure
        if swing.swing_type == SwingType.SWING_LOW and recent_low_structure is None:
            recent_low_structure = swing.structure
        if recent_high_structure is not None and recent_low_structure is not None:
            break

    if recent_high_structure == StructureType.HH and recent_low_structure == StructureType.HL:
        return Bias.BULLISH
    if recent_high_structure == StructureType.LH and recent_low_structure == StructureType.LL:
        return Bias.BEARISH
    return Bias.NONE
