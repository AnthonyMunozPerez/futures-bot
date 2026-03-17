"""Candlestick chart visualization with FVG zones, entries, and exits.

Uses mplfinance for professional candlestick charts with overlay markers.
"""

import re
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mplfinance as mpf

from src.strategy.fvg_detector import detect_fvgs
from src.backtest.engine import Trade, TradeStatus, SignalDirection


def plot_backtest_trades(
    data: pd.DataFrame,
    trades: list[Trade],
    fvgs: pd.DataFrame | None = None,
    instrument: str = "MNQ",
    title: str | None = None,
    output_dir: str = "output",
    max_candles: int = 200,
) -> str:
    """Plot candlestick chart with FVG zones and trade markers.

    Args:
        data: OHLCV DataFrame with DatetimeIndex.
        trades: List of Trade objects to plot.
        fvgs: Optional pre-computed FVGs. If None, will detect from data.
        instrument: Instrument name for title.
        title: Custom chart title.
        output_dir: Directory to save PNG.
        max_candles: Maximum candles to display (crops to most recent).

    Returns:
        Path to saved PNG file.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Crop to max candles
    if len(data) > max_candles:
        data = data.tail(max_candles)

    # Detect FVGs if not provided
    if fvgs is None:
        fvgs = detect_fvgs(data)

    # Build the chart
    style = mpf.make_mpf_style(
        base_mpf_style="nightclouds",
        gridstyle=":",
        gridcolor="#333333",
    )

    # Prepare addplots for entry/exit markers
    addplots = []

    # Create entry and exit marker series
    long_entries = pd.Series(np.nan, index=data.index)
    short_entries = pd.Series(np.nan, index=data.index)
    tp_exits = pd.Series(np.nan, index=data.index)
    sl_exits = pd.Series(np.nan, index=data.index)

    for trade in trades:
        # Entry markers
        if trade.entry_time in data.index:
            if trade.direction == SignalDirection.LONG:
                long_entries[trade.entry_time] = trade.entry_price
            else:
                short_entries[trade.entry_time] = trade.entry_price

        # Exit markers
        if trade.exit_time and trade.exit_time in data.index:
            if trade.status == TradeStatus.CLOSED_TP:
                tp_exits[trade.exit_time] = trade.exit_price
            elif trade.status == TradeStatus.CLOSED_SL:
                sl_exits[trade.exit_time] = trade.exit_price

    if long_entries.notna().any():
        addplots.append(mpf.make_addplot(
            long_entries, type="scatter", markersize=100,
            marker="^", color="#22C55E",
        ))
    if short_entries.notna().any():
        addplots.append(mpf.make_addplot(
            short_entries, type="scatter", markersize=100,
            marker="v", color="#EF4444",
        ))
    if tp_exits.notna().any():
        addplots.append(mpf.make_addplot(
            tp_exits, type="scatter", markersize=80,
            marker="D", color="#3B82F6",
        ))
    if sl_exits.notna().any():
        addplots.append(mpf.make_addplot(
            sl_exits, type="scatter", markersize=80,
            marker="x", color="#F59E0B",
        ))

    chart_title = title or f"{instrument} — FVG Strategy Backtest"

    plot_kwargs = dict(
        type="candle",
        style=style,
        title=chart_title,
        volume=True,
        figsize=(18, 10),
        returnfig=True,
    )
    if addplots:
        plot_kwargs["addplot"] = addplots

    fig, axes = mpf.plot(data, **plot_kwargs)

    # Draw FVG zones as shaded rectangles
    ax = axes[0]
    for _, fvg in fvgs.iterrows():
        if fvg["candle_index"] not in data.index:
            continue

        # Find the x-position of the FVG
        try:
            x_start = data.index.get_loc(fvg["candle_index"])
        except KeyError:
            continue

        # Extend FVG zone to the right (until filled or end of chart)
        x_end = len(data) - 1

        color = "#22C55E" if fvg["type"] == "bullish" else "#EF4444"
        alpha = 0.08 if fvg.get("filled", False) else 0.15

        rect = mpatches.Rectangle(
            (x_start - 0.5, fvg["bottom"]),
            x_end - x_start + 1,
            fvg["top"] - fvg["bottom"],
            linewidth=0.5,
            edgecolor=color,
            facecolor=color,
            alpha=alpha,
        )
        ax.add_patch(rect)

    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor="#22C55E", alpha=0.15, label="Bullish FVG"),
        mpatches.Patch(facecolor="#EF4444", alpha=0.15, label="Bearish FVG"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#22C55E",
                    markersize=10, label="Long Entry"),
        plt.Line2D([0], [0], marker="v", color="w", markerfacecolor="#EF4444",
                    markersize=10, label="Short Entry"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#3B82F6",
                    markersize=8, label="TP Hit"),
        plt.Line2D([0], [0], marker="x", color="w", markerfacecolor="#F59E0B",
                    markersize=10, label="SL Hit"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    inst = instrument.lower()
    existing = list(Path(output_dir).glob(f"{inst}_trades_*.png"))
    nums = [int(m.group(1)) for f in existing if (m := re.search(r'_(\d+)\.png$', f.name))]
    next_num = max(nums, default=0) + 1
    filepath = f"{output_dir}/{inst}_trades_{next_num}.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return filepath


def plot_fvg_zones(
    data: pd.DataFrame,
    instrument: str = "MNQ",
    min_gap_size: float = 0,
    output_dir: str = "output",
) -> str:
    """Plot candlestick chart with just FVG zones (no trades).

    Useful for visual validation of FVG detection.
    """
    fvgs = detect_fvgs(data, min_gap_size=min_gap_size)
    return plot_backtest_trades(
        data, trades=[], fvgs=fvgs,
        instrument=instrument, output_dir=output_dir,
        title=f"{instrument} — Fair Value Gaps",
    )
