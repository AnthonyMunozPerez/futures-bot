"""Draw On Liquidity (DOL) manager.

Combines session levels and swing points into DOL levels, detects
sweeps, determines bias, and provides take profit targets.
"""

from src.strategy.models import (
    Bias, DOLLevel, DOLSide, SessionLevel, SweepEvent, SwingPoint, SwingType,
    StructureType,
)


def build_dol_levels(
    session_levels: list[SessionLevel],
    swing_points: list[SwingPoint],
    include_swing_dol: bool = True,
) -> list[DOLLevel]:
    """Build DOL levels from session levels and optionally swing points.

    Session levels: Asia H/L, London H/L → always included.
    Swing points: HH/LH → upside DOL, LL/HL → downside DOL.

    Args:
        session_levels: Pre-computed session highs/lows for the trading day.
        swing_points: Detected swing points with structure classification.
        include_swing_dol: Whether to add swing-based DOL levels.

    Returns:
        list of DOLLevel objects.
    """
    levels: list[DOLLevel] = []

    for sl in session_levels:
        source = f"{sl.session_name}_{sl.side.value}"
        levels.append(DOLLevel(
            price=sl.price,
            side=sl.side,
            source=source,
        ))

    if include_swing_dol:
        for sp in swing_points:
            if sp.structure is None:
                continue
            if sp.swing_type == SwingType.SWING_HIGH:
                levels.append(DOLLevel(
                    price=sp.price,
                    side=DOLSide.UPSIDE,
                    source=f"swing_{sp.structure.name.lower()}",
                ))
            elif sp.swing_type == SwingType.SWING_LOW:
                levels.append(DOLLevel(
                    price=sp.price,
                    side=DOLSide.DOWNSIDE,
                    source=f"swing_{sp.structure.name.lower()}",
                ))

    return levels


def check_sweep(
    dol_levels: list[DOLLevel],
    bar_high: float,
    bar_low: float,
    bar_index: int,
    timestamp=None,
) -> SweepEvent | None:
    """Check if a bar sweeps any un-swept DOL level.

    Downside sweep: bar low goes below a downside DOL level.
    Upside sweep: bar high goes above an upside DOL level.

    Returns the first un-swept DOL level that was taken, or None.
    """
    for level in dol_levels:
        if level.swept:
            continue

        if level.side == DOLSide.DOWNSIDE and bar_low <= level.price:
            level.swept = True
            level.sweep_bar = bar_index
            return SweepEvent(
                level=level,
                sweep_bar=bar_index,
                sweep_timestamp=timestamp,
            )
        elif level.side == DOLSide.UPSIDE and bar_high >= level.price:
            level.swept = True
            level.sweep_bar = bar_index
            return SweepEvent(
                level=level,
                sweep_bar=bar_index,
                sweep_timestamp=timestamp,
            )

    return None


def confirm_sweep(
    pending_sweep: SweepEvent,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    bar_index: int,
    confirmation_bars: int = 1,
) -> bool:
    """Check if a sweep is confirmed (price rejects back from the level).

    For downside sweeps: confirmed if bar closes ABOVE the swept level (rejection).
    For upside sweeps: confirmed if bar closes BELOW the swept level (rejection).

    Args:
        pending_sweep: The sweep event to confirm.
        bar_high/low/close: Current bar OHLC.
        bar_index: Current bar index.
        confirmation_bars: How many bars after sweep to wait (minimum).

    Returns:
        True if sweep is confirmed on this bar.
    """
    if bar_index <= pending_sweep.sweep_bar:
        return False

    if bar_index - pending_sweep.sweep_bar < confirmation_bars:
        return False

    level = pending_sweep.level

    if level.side == DOLSide.DOWNSIDE:
        # Downside sweep confirmed: bar closes ABOVE level (holds back = rejection)
        if bar_close > level.price:
            pending_sweep.confirmed = True
            pending_sweep.confirmation_bar = bar_index
            return True
    elif level.side == DOLSide.UPSIDE:
        # Upside sweep confirmed: bar closes BELOW level (holds back = rejection)
        if bar_close < level.price:
            pending_sweep.confirmed = True
            pending_sweep.confirmation_bar = bar_index
            return True

    return False


def determine_bias(sweep: SweepEvent) -> Bias:
    """Determine directional bias from a confirmed sweep.

    Downside DOL swept → price grabbed sell-side liquidity → BULLISH
    Upside DOL swept → price grabbed buy-side liquidity → BEARISH
    """
    if sweep.level.side == DOLSide.DOWNSIDE:
        return Bias.BULLISH
    elif sweep.level.side == DOLSide.UPSIDE:
        return Bias.BEARISH
    return Bias.NONE


def check_both_sides_swept(dol_levels: list[DOLLevel]) -> bool:
    """Check if both upside and downside DOL levels have been swept.

    If both sides swept → no trade today (bias = NONE).
    """
    upside_swept = any(l.swept for l in dol_levels if l.side == DOLSide.UPSIDE)
    downside_swept = any(l.swept for l in dol_levels if l.side == DOLSide.DOWNSIDE)
    return upside_swept and downside_swept


def get_target_levels(
    bias: Bias,
    dol_levels: list[DOLLevel],
    entry_price: float,
) -> list[DOLLevel]:
    """Get take-profit target DOL levels sorted by distance from entry.

    For BULLISH bias: targets are upside DOL levels above entry.
    For BEARISH bias: targets are downside DOL levels below entry.

    Returns targets sorted closest-first.
    """
    targets: list[DOLLevel] = []

    if bias == Bias.BULLISH:
        for level in dol_levels:
            if level.side == DOLSide.UPSIDE and level.price > entry_price:
                targets.append(level)
        targets.sort(key=lambda l: l.price)  # closest first (ascending)
    elif bias == Bias.BEARISH:
        for level in dol_levels:
            if level.side == DOLSide.DOWNSIDE and level.price < entry_price:
                targets.append(level)
        targets.sort(key=lambda l: l.price, reverse=True)  # closest first (descending)

    return targets
