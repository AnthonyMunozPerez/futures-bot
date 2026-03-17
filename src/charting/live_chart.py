"""Live-updating matplotlib chart for monitoring candles + FVG zones.

Renders a non-blocking matplotlib window that redraws every tick.
Shows candlesticks, FVG zones, and open position levels (entry/SL/TP).
Updates silently in-place without stealing window focus.
"""

import logging

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import mplfinance as mpf

logger = logging.getLogger(__name__)


class LiveChart:
    """Live-updating candlestick chart with FVG zones and position markers."""

    def __init__(self, instrument: str, max_candles: int = 12):
        self.instrument = instrument
        self.max_candles = max_candles
        self._fig = None
        self._shown = False
        self._style = mpf.make_mpf_style(
            base_mpf_style="nightclouds",
            gridstyle=":",
            gridcolor="#333333",
        )

    def update(self, data: pd.DataFrame, fvgs: pd.DataFrame, open_trade=None):
        """Redraw the chart with latest data.

        Args:
            data: OHLCV DataFrame with DatetimeIndex.
            fvgs: FVG DataFrame from detect_fvgs / update_fvg_fill_status.
            open_trade: Optional Trade object with entry_price, stop_loss, take_profit.
        """
        if data.empty:
            return

        # Crop to last N candles
        plot_data = data.tail(self.max_candles).copy()

        # Timestamp from the actual candle data, not system clock
        last_candle_time = plot_data.index[-1]
        if hasattr(last_candle_time, 'strftime'):
            data_timestamp = last_candle_time.strftime("%H:%M ET")
        else:
            data_timestamp = str(last_candle_time)

        title = f"{self.instrument} — Live FVG Monitor | Last bar: {data_timestamp}"

        # Prepare addplots for open position levels
        addplots = []
        if open_trade is not None:
            entry_line = pd.Series(open_trade.entry_price, index=plot_data.index)
            addplots.append(mpf.make_addplot(
                entry_line, color="white", linestyle="-", width=0.8,
            ))

            sl_line = pd.Series(open_trade.stop_loss, index=plot_data.index)
            addplots.append(mpf.make_addplot(
                sl_line, color="#EF4444", linestyle="--", width=0.8,
            ))

            tp_line = pd.Series(open_trade.take_profit, index=plot_data.index)
            addplots.append(mpf.make_addplot(
                tp_line, color="#22C55E", linestyle="--", width=0.8,
            ))

        plot_kwargs = dict(
            type="candle",
            style=self._style,
            title=title,
            volume=True,
            figsize=(16, 9),
            returnfig=True,
        )
        if addplots:
            plot_kwargs["addplot"] = addplots

        # On first call, create the figure and show it once.
        # On subsequent calls, close the old figure's content and reuse the window.
        if self._fig is not None:
            # Clear previous figure content but keep the window alive
            self._fig.clf()

        self._fig, axes = mpf.plot(plot_data, **plot_kwargs)
        ax = axes[0]

        # Draw FVG zones as shaded rectangles
        for _, fvg in fvgs.iterrows():
            if fvg["candle_index"] not in plot_data.index:
                continue

            try:
                x_start = plot_data.index.get_loc(fvg["candle_index"])
            except KeyError:
                continue

            x_end = len(plot_data) - 1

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

        # Annotate current price
        last_close = float(plot_data.iloc[-1]["Close"])
        ax.annotate(
            f"{last_close:,.2f}",
            xy=(len(plot_data) - 1, last_close),
            xytext=(10, 0),
            textcoords="offset points",
            color="white",
            fontsize=9,
            fontweight="bold",
            va="center",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E3A5F", edgecolor="none"),
        )

        # Add legend
        legend_elements = [
            mpatches.Patch(facecolor="#22C55E", alpha=0.15, label="Bullish FVG"),
            mpatches.Patch(facecolor="#EF4444", alpha=0.15, label="Bearish FVG"),
        ]
        if open_trade is not None:
            legend_elements.extend([
                plt.Line2D([0], [0], color="white", linestyle="-", linewidth=1, label="Entry"),
                plt.Line2D([0], [0], color="#EF4444", linestyle="--", linewidth=1, label="Stop Loss"),
                plt.Line2D([0], [0], color="#22C55E", linestyle="--", linewidth=1, label="Take Profit"),
            ])
        ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

        if not self._shown:
            # First render — show the window once
            plt.show(block=False)
            self._shown = True

        # Silently redraw canvas in-place — no focus steal
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def close(self):
        """Close the chart window."""
        if self._fig is not None:
            plt.close(self._fig)
            self._fig = None
            self._shown = False
