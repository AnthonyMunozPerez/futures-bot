"""Signal generation from detected FVGs.

Takes FVG data and price action, produces trade signals
with entry, stop loss, and take profit levels.
"""

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from src.strategy.fvg_detector import detect_fvgs, update_fvg_fill_status, get_active_fvgs
from src.strategy.filters import is_in_session, passes_volume_filter, check_max_trades
from src.strategy.trend_detector import TrendDirection


class SignalDirection(Enum):
    LONG = "long"
    SHORT = "short"


@dataclass
class TradeSignal:
    direction: SignalDirection
    entry_price: float
    stop_loss: float
    take_profit: float
    sl_distance: float      # Points from entry to SL
    tp_distance: float      # Points from entry to TP
    fvg_top: float
    fvg_bottom: float
    fvg_midpoint: float
    timestamp: pd.Timestamp
    instrument: str


class SignalGenerator:
    """Generates trade signals from FVG patterns and price data."""

    def __init__(self, config: dict):
        self.retest_level = config.get("entry", {}).get("retest_level", "edge")
        self.rr_ratio = config.get("exit", {}).get("risk_reward_ratio", 3.0)
        self.sl_mode = config.get("exit", {}).get("sl_mode", "beyond_fvg")
        self.sl_buffer = config.get("exit", {}).get("sl_buffer", {})
        self.min_gap_size = config.get("fvg", {}).get("min_gap_size", {})
        self.sessions = config.get("session", {}).get("active_sessions", None)
        self.max_trades = config.get("filters", {}).get("max_trades_per_day", 5)
        self.min_volume = config.get("filters", {}).get("min_volume", 0)

    def generate_signals(
        self,
        data: pd.DataFrame,
        instrument: str = "MNQ",
        current_trade_count: int = 0,
        trend_direction: TrendDirection | None = None,
        live_mode: bool = False,
    ) -> list[TradeSignal]:
        """Scan data for FVG-based trade signals.

        For backtesting: scans all data and returns signals at each bar.
        For live: pass recent candles, get signals for the latest bar.
        """
        min_gap = self.min_gap_size.get(instrument, 0)
        buffer = self.sl_buffer.get(instrument, 2.0)

        # Detect all FVGs
        fvgs = detect_fvgs(data, min_gap_size=min_gap)
        if fvgs.empty:
            return []

        # Update fill status
        fvgs = update_fvg_fill_status(fvgs, data)

        # Filter FVGs by trend direction
        if trend_direction == TrendDirection.BULLISH:
            fvgs = fvgs[fvgs["type"] == "bullish"]
        elif trend_direction == TrendDirection.BEARISH:
            fvgs = fvgs[fvgs["type"] == "bearish"]
        elif trend_direction == TrendDirection.NEUTRAL:
            return []

        if fvgs.empty:
            return []

        return self._signals_on_retest(fvgs, data, instrument, buffer, current_trade_count, live_mode)

    def _signals_on_retest(
        self,
        fvgs: pd.DataFrame,
        data: pd.DataFrame,
        instrument: str,
        buffer: float,
        current_trade_count: int,
        live_mode: bool = False,
    ) -> list[TradeSignal]:
        """Generate signals when price retests an unfilled FVG zone."""
        signals = []
        active_fvgs = get_active_fvgs(fvgs, unfilled_only=True)

        for _, fvg in active_fvgs.iterrows():
            formation_idx = fvg["formation_index"]
            # Look for retests after the FVG formed (after candle 3)
            start_idx = formation_idx + 2
            if live_mode:
                start_idx = max(start_idx, len(data) - 1)  # only check the last bar

            for bar_idx in range(start_idx, len(data)):
                bar = data.iloc[bar_idx]
                timestamp = data.index[bar_idx]

                if not self._passes_filters(data, bar_idx, timestamp, current_trade_count + len(signals)):
                    continue

                # Check if this bar retests the FVG zone
                retested = False
                if fvg["type"] == "bullish":
                    # Price dips into the bullish FVG zone (touches top or enters zone)
                    if bar["Low"] <= fvg["top"]:
                        retested = True
                elif fvg["type"] == "bearish":
                    # Price pushes up into the bearish FVG zone
                    if bar["High"] >= fvg["bottom"]:
                        retested = True

                if retested:
                    signal = self._create_signal(fvg, bar, instrument, buffer, timestamp)
                    if signal:
                        signals.append(signal)
                        break  # Only break when signal was actually created

        return signals

    def _create_signal(
        self,
        fvg: pd.Series,
        bar: pd.Series,
        instrument: str,
        buffer: float,
        timestamp: pd.Timestamp,
    ) -> TradeSignal | None:
        """Create a TradeSignal from an FVG and price bar."""
        if fvg["type"] == "bullish":
            direction = SignalDirection.LONG
            if self.retest_level == "midpoint":
                entry = fvg["midpoint"]
            else:
                entry = fvg["top"]  # Enter at top edge of FVG

            sl = fvg["bottom"] - buffer
            sl_distance = entry - sl
            tp_distance = sl_distance * self.rr_ratio
            tp = entry + tp_distance

        elif fvg["type"] == "bearish":
            direction = SignalDirection.SHORT
            if self.retest_level == "midpoint":
                entry = fvg["midpoint"]
            else:
                entry = fvg["bottom"]  # Enter at bottom edge of FVG

            sl = fvg["top"] + buffer
            sl_distance = sl - entry
            tp_distance = sl_distance * self.rr_ratio
            tp = entry - tp_distance

        else:
            return None

        if sl_distance <= 0:
            return None

        return TradeSignal(
            direction=direction,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            sl_distance=sl_distance,
            tp_distance=tp_distance,
            fvg_top=fvg["top"],
            fvg_bottom=fvg["bottom"],
            fvg_midpoint=fvg["midpoint"],
            timestamp=timestamp,
            instrument=instrument,
        )

    def _passes_filters(
        self,
        data: pd.DataFrame,
        bar_idx: int,
        timestamp: pd.Timestamp,
        trade_count: int,
    ) -> bool:
        """Check all filters for a potential signal."""
        if not is_in_session(timestamp, self.sessions):
            return False
        if not passes_volume_filter(data, bar_idx, self.min_volume):
            return False
        if not check_max_trades(trade_count, self.max_trades):
            return False
        return True

