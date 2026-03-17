"""Market Structure Shift (MSS) detection.

After a confirmed DOL sweep, watches for a structural break that
confirms the new directional bias:
- BULLISH bias → bar closes above recent swing high = bullish MSS
- BEARISH bias → bar closes below recent swing low = bearish MSS
"""

import pandas as pd

from src.strategy.models import Bias, MSSEvent, SwingPoint, SwingType


def check_mss(
    bar_close: float,
    bar_index: int,
    timestamp: pd.Timestamp,
    bias: Bias,
    recent_swings: list[SwingPoint],
) -> MSSEvent | None:
    """Check if current bar creates a Market Structure Shift.

    For BULLISH bias (after downside sweep):
      - Look for the most recent swing high
      - If bar closes above it → bullish MSS confirmed

    For BEARISH bias (after upside sweep):
      - Look for the most recent swing low
      - If bar closes below it → bearish MSS confirmed

    Args:
        bar_close: Current bar's close price.
        bar_index: Current bar index.
        timestamp: Current bar timestamp.
        bias: Current directional bias from DOL sweep.
        recent_swings: List of detected swing points (chronological order).

    Returns:
        MSSEvent if MSS confirmed, else None.
    """
    if bias == Bias.NONE:
        return None

    if not recent_swings:
        return None

    if bias == Bias.BULLISH:
        # Find most recent swing high
        target_swing = None
        for swing in reversed(recent_swings):
            if swing.swing_type == SwingType.SWING_HIGH:
                target_swing = swing
                break

        if target_swing is None:
            return None

        # Close above the swing high = bullish MSS
        if bar_close > target_swing.price:
            return MSSEvent(
                bias=Bias.BULLISH,
                break_price=target_swing.price,
                break_bar=bar_index,
                break_timestamp=timestamp,
                broken_swing=target_swing,
            )

    elif bias == Bias.BEARISH:
        # Find most recent swing low
        target_swing = None
        for swing in reversed(recent_swings):
            if swing.swing_type == SwingType.SWING_LOW:
                target_swing = swing
                break

        if target_swing is None:
            return None

        # Close below the swing low = bearish MSS
        if bar_close < target_swing.price:
            return MSSEvent(
                bias=Bias.BEARISH,
                break_price=target_swing.price,
                break_bar=bar_index,
                break_timestamp=timestamp,
                broken_swing=target_swing,
            )

    return None
