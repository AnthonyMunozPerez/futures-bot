"""Backtesting simulation engine.

Runs the Blastoise DOL -> MSS -> IFVG strategy over historical data,
simulating trade execution with configurable slippage and commission costs.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

import pandas as pd
import numpy as np
import pytz

from src.strategy.fvg_detector import check_body_ratio, check_ifvg
from src.strategy.filters import is_in_ny_session, is_premarket
from src.strategy.signals import SignalDirection
from src.strategy.models import (
    Bias, DailyState, IFVGZone, MSSEvent, PendingEntry, PendingRetestEntry,
    SwingPoint, SwingType,
)
from src.strategy.swing_detector import detect_swing, classify_structure
from src.strategy.session_levels import compute_session_levels, get_trading_date
from src.strategy.dol_manager import (
    build_dol_levels, check_sweep, confirm_sweep, determine_bias,
    check_both_sides_swept, get_target_levels,
)
from src.strategy.mss_detector import check_mss
from src.risk.position_sizer import PositionSizer
from src.risk.prop_firm_rules import PropFirmRules


def _record_entry_hour(stats, entry_time: pd.Timestamp, tz_str: str):
    """Record entry hour in ET for entries_by_hour histogram."""
    try:
        et = pytz.timezone(tz_str)
        if entry_time.tzinfo is None:
            utc_time = pytz.utc.localize(entry_time.to_pydatetime())
            et_time = utc_time.astimezone(et)
        else:
            et_time = entry_time.to_pydatetime().astimezone(et)
        hour = et_time.hour
    except Exception:
        hour = entry_time.hour
    stats.entries_by_hour[hour] = stats.entries_by_hour.get(hour, 0) + 1


class TradeStatus(Enum):
    OPEN = "open"
    CLOSED_TP = "closed_tp"
    CLOSED_SL = "closed_sl"
    CLOSED_FLATTEN = "closed_flatten"


@dataclass
class PipelineStats:
    """Counters for each pipeline stage, used for funnel analysis."""
    trading_days: int = 0
    days_with_dol_levels: int = 0
    days_with_trades: int = 0
    sweep_detected: int = 0
    sweep_timed_out: int = 0
    sweep_confirmed: int = 0
    both_sides_killed: int = 0
    mss_triggered: int = 0
    mss_stale_reset: int = 0
    mss_auto_from_sweep: int = 0
    fvg_detected: int = 0
    fvg_passed_filters: int = 0
    fvg_filtered_by_candle_range: int = 0
    fvg_filtered_by_body_ratio: int = 0
    ifvg_detected: int = 0
    ifvg_filled_same_bar: int = 0
    ifvg_filled_next_bar: int = 0
    ifvg_pending_expired: int = 0
    ifvg_market_fallback: int = 0
    fvg_retest_detected: int = 0
    fvg_retest_filled_same_bar: int = 0
    fvg_retest_filled_next_bar: int = 0
    fvg_retest_pending_expired: int = 0
    fvg_retest_entries: int = 0
    entries: int = 0
    entries_by_hour: dict = field(default_factory=dict)


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp | None
    direction: SignalDirection
    instrument: str
    entry_price: float
    exit_price: float | None
    stop_loss: float
    take_profit: float
    contracts: int
    status: TradeStatus
    pnl: float = 0.0
    commission: float = 0.0
    slippage_cost: float = 0.0
    net_pnl: float = 0.0
    fvg_top: float = 0.0
    fvg_bottom: float = 0.0
    dol_swept: str = ""
    bias: str = ""
    mss_price: float = 0.0
    ifvg_top: float = 0.0
    ifvg_bottom: float = 0.0
    entry_type: str = ""  # "ifvg" or "fvg_retest"


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity_curve: list[float]
    equity_timestamps: list[pd.Timestamp]
    starting_balance: float
    ending_balance: float
    instrument: str
    timeframe: str
    data_start: pd.Timestamp
    data_end: pd.Timestamp
    pipeline_stats: PipelineStats | None = None


class BacktestEngine:
    """Simulates strategy execution on historical data."""

    def __init__(
        self,
        strategy_config: dict,
        risk_config: dict,
    ):
        self.strategy_config = strategy_config
        self.risk_config = risk_config

        self.position_sizer = PositionSizer(risk_config, strategy_config)
        self.prop_rules = PropFirmRules(risk_config)

        costs = risk_config.get("costs", {})
        self.commission_per_contract = costs.get("commission_per_contract", 3.50)
        self.slippage_ticks = costs.get("slippage_ticks", 1)

        self.instruments = strategy_config.get("instruments", {})

    def run(
        self,
        data: pd.DataFrame,
        instrument: str = "MNQ",
        data_1m: pd.DataFrame | None = None,
        progress_callback: "Callable[[int, int, pd.Timestamp], None] | None" = None,
    ) -> BacktestResult:
        """Run backtest over historical data.

        Executes the Blastoise DOL -> MSS -> IFVG pipeline bar-by-bar.
        When data_1m is provided, detection runs on 5m bars aggregated
        from the sub-bar data, but entry/exit fills are resolved on the
        underlying sub-bars for accurate SL vs TP ordering.

        Args:
            data: OHLCV DataFrame with DatetimeIndex.
            instrument: "MNQ" or "MES".
            data_1m: Optional sub-bar OHLCV DataFrame for fill resolution.
            progress_callback: Optional (current, total, timestamp) callback.

        Returns:
            BacktestResult with trade log and equity curve.
        """
        return self._run_blastoise(data, instrument, data_1m, progress_callback)

    # Sub-bar helpers

    def _get_sub_bars(
        self, data_1m: pd.DataFrame, bar_5m_start: pd.Timestamp,
    ) -> pd.DataFrame:
        """Return 1m candles within a 5m window."""
        end = bar_5m_start + timedelta(minutes=5)
        mask = (data_1m.index >= bar_5m_start) & (data_1m.index < end)
        return data_1m.loc[mask]

    def _find_entry_fill(
        self,
        sub_bars: pd.DataFrame,
        entry_price: float,
        direction: SignalDirection,
    ) -> tuple[pd.Timestamp, bool] | None:
        """Find the first 1m bar where the limit entry order fills.

        Returns (timestamp, True) or None if no fill.
        """
        if sub_bars.empty:
            return None
        if direction == SignalDirection.LONG:
            hits = sub_bars["Low"].values <= entry_price
        else:
            hits = sub_bars["High"].values >= entry_price
        if not hits.any():
            return None
        idx = np.argmax(hits)
        return (sub_bars.index[idx], True)

    def _find_exit_on_sub_bars(
        self,
        sub_bars: pd.DataFrame,
        trade: Trade,
        point_value: float,
        slippage_points: float,
    ) -> Trade | None:
        """Replay 1m bars to find whether SL or TP hits first.

        If both hit on the same 1m bar, assumes SL first (conservative).
        """
        if sub_bars.empty:
            return None

        lows = sub_bars["Low"].values
        highs = sub_bars["High"].values

        if trade.direction == SignalDirection.LONG:
            sl_hits = lows <= trade.stop_loss
            tp_hits = highs >= trade.take_profit
        else:
            sl_hits = highs >= trade.stop_loss
            tp_hits = lows <= trade.take_profit

        either = sl_hits | tp_hits
        if not either.any():
            return None

        first_idx = np.argmax(either)
        ts = sub_bars.index[first_idx]

        if sl_hits[first_idx]:
            return self._close_trade(
                trade, trade.stop_loss, ts,
                TradeStatus.CLOSED_SL, point_value, slippage_points,
                is_limit_exit=False,
            )
        return self._close_trade(
            trade, trade.take_profit, ts,
            TradeStatus.CLOSED_TP, point_value, slippage_points,
            is_limit_exit=True,
        )

    def _check_exit(
        self,
        trade: Trade,
        bar: pd.Series,
        timestamp: pd.Timestamp,
        point_value: float,
        slippage_points: float,
    ) -> Trade | None:
        """Check if SL or TP was hit on this bar."""
        if trade.direction == SignalDirection.LONG:
            # Check SL first (worst case)
            if bar["Low"] <= trade.stop_loss:
                return self._close_trade(
                    trade, trade.stop_loss, timestamp,
                    TradeStatus.CLOSED_SL, point_value, slippage_points,
                    is_limit_exit=False,
                )
            # Check TP
            if bar["High"] >= trade.take_profit:
                return self._close_trade(
                    trade, trade.take_profit, timestamp,
                    TradeStatus.CLOSED_TP, point_value, slippage_points,
                    is_limit_exit=True,
                )
        else:  # SHORT
            # Check SL first
            if bar["High"] >= trade.stop_loss:
                return self._close_trade(
                    trade, trade.stop_loss, timestamp,
                    TradeStatus.CLOSED_SL, point_value, slippage_points,
                    is_limit_exit=False,
                )
            # Check TP
            if bar["Low"] <= trade.take_profit:
                return self._close_trade(
                    trade, trade.take_profit, timestamp,
                    TradeStatus.CLOSED_TP, point_value, slippage_points,
                    is_limit_exit=True,
                )

        return None

    def _close_trade(
        self,
        trade: Trade,
        exit_price: float,
        exit_time: pd.Timestamp,
        status: TradeStatus,
        point_value: float,
        slippage_points: float,
        is_limit_exit: bool = False,
    ) -> Trade:
        """Close a trade and calculate P&L."""
        # Limit exits (TP) fill at exact price, no slippage
        if is_limit_exit:
            fill_price = exit_price
        elif trade.direction == SignalDirection.LONG:
            fill_price = exit_price - slippage_points
        else:
            fill_price = exit_price + slippage_points

        if trade.direction == SignalDirection.LONG:
            pnl_points = fill_price - trade.entry_price
        else:
            pnl_points = trade.entry_price - fill_price

        pnl = pnl_points * point_value * trade.contracts
        slippage_cost = slippage_points * point_value * trade.contracts * 2  # Entry + exit
        net_pnl = pnl - trade.commission

        trade.exit_price = fill_price
        trade.exit_time = exit_time
        trade.status = status
        trade.pnl = pnl
        trade.slippage_cost = slippage_cost
        trade.net_pnl = net_pnl

        return trade

    # Blastoise strategy pipeline

    def _run_blastoise(
        self,
        data: pd.DataFrame,
        instrument: str = "MNQ",
        data_1m: pd.DataFrame | None = None,
        progress_callback=None,
    ) -> BacktestResult:
        """Run the Blastoise DOL -> MSS -> IFVG strategy.

        Pipeline per day:
        1. Pre-compute Asia/London session levels as DOL
        2. Pre-market: detect swings, add to DOL, no trading
        3. NY session: watch for DOL sweep -> MSS -> IFVG entry
        4. Fixed SL, DOL-level TP with partial exits
        """
        spec = self.instruments.get(instrument, {})
        tick_size = spec.get("tick_size", 0.25)
        point_value = spec.get("point_value", 2.0)
        slippage_points = self.slippage_ticks * tick_size

        fvg_config = self.strategy_config.get("fvg", {})
        min_candle_range = fvg_config.get("min_candle_range", {}).get(instrument, 40.0)
        min_body_ratio = fvg_config.get("min_body_ratio", 0.90)

        entry_config = self.strategy_config.get("entry", {})
        allow_ifvg = entry_config.get("allow_ifvg", True)
        ifvg_entry_mode = entry_config.get("ifvg_entry_mode", "limit_edge")
        market_fallback_after_bars = entry_config.get("market_fallback_after_bars", 0)
        allow_fvg_retest = entry_config.get("allow_fvg_retest", False)
        fvg_retest_level = entry_config.get("fvg_retest_level", "edge")
        last_entry_hour = entry_config.get("last_entry_hour", 0)

        exit_config = self.strategy_config.get("exit", {})
        sl_fixed = exit_config.get("sl_fixed_points", {}).get(instrument, 30.0)
        min_rr = exit_config.get("min_rr_ratio", 2.0)
        fallback_rr = exit_config.get("fallback_rr_ratio", 3.0)

        session_config = self.strategy_config.get("session", {})
        trading_session = session_config.get("trading_session", {})
        ny_start_str = trading_session.get("start", "09:30")
        ny_end_str = trading_session.get("end", "16:00")
        ny_tz = trading_session.get("timezone", "US/Eastern")

        from datetime import time as dt_time
        ny_start = dt_time(*map(int, ny_start_str.split(":")))
        ny_end = dt_time(*map(int, ny_end_str.split(":")))

        flatten_minutes = session_config.get("flatten_before_close_minutes", 5)
        ny_end_dt = datetime.combine(datetime.today(), ny_end)
        flatten_time = (ny_end_dt - timedelta(minutes=flatten_minutes)).time()

        dol_config = self.strategy_config.get("dol", {})
        confirmation_bars = dol_config.get("confirmation_bars", 1)
        sweep_timeout_bars = dol_config.get("sweep_timeout_bars", 20)
        include_swing_dol = dol_config.get("include_swing_dol", True)

        mss_config = self.strategy_config.get("mss", {})
        auto_mss_on_confirm = mss_config.get("auto_mss_on_sweep_confirm", False)
        stale_mss_bars = mss_config.get("stale_mss_bars", 20)
        max_mss_resets = mss_config.get("max_mss_resets", 3)

        swing_config = self.strategy_config.get("swing", {})
        swing_lookback = swing_config.get("lookback", 2)

        max_trades = self.strategy_config.get("filters", {}).get("max_trades_per_day", 3)

        # Sub-bar execution: aggregate sub-bars to 5m for detection
        use_sub_bars = False
        if data_1m is not None and not data_1m.empty:
            use_sub_bars = True
            data = data_1m.resample("5min").agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }).dropna()

        # Pre-index sub-bars
        sub_bar_lookup: dict[pd.Timestamp, pd.DataFrame] = {}
        _empty_sub: pd.DataFrame = pd.DataFrame()
        if use_sub_bars:
            for ts, group in data_1m.groupby(data_1m.index.floor('5min')):
                sub_bar_lookup[ts] = group
            _empty_sub = data_1m.iloc[:0]

        # Pre-compute session levels for all dates
        all_session_levels = compute_session_levels(data)

        account = self.prop_rules.create_account_state()
        trades: list[Trade] = []
        open_trade: Trade | None = None
        equity_curve = [account.current_balance]
        equity_timestamps = [data.index[0]]

        highs = data["High"].values
        lows = data["Low"].values
        closes = data["Close"].values
        opens = data["Open"].values

        current_day = None
        daily_state: DailyState | None = None
        last_exit_time: pd.Timestamp | None = None

        # Swing detection state (persists across bars, resets daily)
        all_swings: list = []

        # Pending sweep awaiting confirmation
        pending_sweep = None
        # Pending limit order awaiting sub-bar fill
        pending_entry: PendingEntry | None = None
        # Pending FVG retest limit order awaiting sub-bar fill
        pending_retest: PendingRetestEntry | None = None

        # Pipeline instrumentation
        stats = PipelineStats()

        report_interval = max(1, len(data) // 50) if progress_callback else 0

        for i in range(len(data)):
            if report_interval and i % report_interval == 0:
                progress_callback(i, len(data), data.index[i])

            bar = data.iloc[i]
            timestamp = data.index[i]

            # Daily reset (trading date uses 18:00 ET boundary)
            bar_date_str = get_trading_date(timestamp)
            if bar_date_str != (daily_state.date_str if daily_state else None):
                # Track days_with_trades from previous day
                if daily_state is not None and daily_state.trade_count > 0:
                    stats.days_with_trades += 1
                current_day = bar_date_str
                account.new_day(current_day)

                session_levels = all_session_levels.get(current_day, [])

                # Carry forward unfilled, un-traded FVGs from previous day
                prev_fvgs = daily_state.active_fvgs if daily_state else []

                daily_state = DailyState(
                    date_str=current_day,
                    session_levels=session_levels,
                )
                # Restore multi-day FVGs
                daily_state.active_fvgs = [
                    fvg for fvg in prev_fvgs
                    if not fvg.get("traded")
                ]

                # Build initial DOL from session levels (swings added during pre-market)
                daily_state.dol_levels = build_dol_levels(session_levels, [], include_swing_dol=False)
                all_swings = []
                pending_sweep = None
                pending_entry = None
                pending_retest = None
                last_exit_time = None

                stats.trading_days += 1
                if session_levels:
                    stats.days_with_dol_levels += 1

            # Prop firm flatten check
            if open_trade and self.prop_rules.should_flatten(timestamp):
                exit_price = bar["Close"]
                open_trade = self._close_trade(
                    open_trade, exit_price, timestamp,
                    TradeStatus.CLOSED_FLATTEN, point_value, slippage_points,
                )
                account.update_balance(open_trade.net_pnl)
                trades.append(open_trade)
                last_exit_time = open_trade.exit_time
                open_trade = None
                daily_state.trade_count += 1

            # EOD flatten before session end
            if open_trade and is_in_ny_session(timestamp, flatten_time, ny_end, ny_tz):
                exit_price = bar["Close"]
                open_trade = self._close_trade(
                    open_trade, exit_price, timestamp,
                    TradeStatus.CLOSED_FLATTEN, point_value, slippage_points,
                )
                account.update_balance(open_trade.net_pnl)
                trades.append(open_trade)
                last_exit_time = open_trade.exit_time
                open_trade = None
                daily_state.trade_count += 1

            # Check SL/TP exit on open trade
            if open_trade:
                exit_result = None
                if use_sub_bars:
                    sub_bars = sub_bar_lookup.get(timestamp, _empty_sub)
                    if not sub_bars.empty:
                        exit_result = self._find_exit_on_sub_bars(
                            sub_bars, open_trade, point_value, slippage_points,
                        )
                    else:
                        exit_result = self._check_exit(open_trade, bar, timestamp, point_value, slippage_points)
                else:
                    exit_result = self._check_exit(open_trade, bar, timestamp, point_value, slippage_points)
                if exit_result:
                    account.update_balance(exit_result.net_pnl)
                    trades.append(exit_result)
                    last_exit_time = exit_result.exit_time
                    open_trade = None
                    daily_state.trade_count += 1

            # Fill pending IFVG limit order from prior bar
            if pending_entry is not None and open_trade is None:
                # Cancel pending entry in flatten window
                in_flatten = is_in_ny_session(timestamp, flatten_time, ny_end, ny_tz)
                if in_flatten or not is_in_ny_session(timestamp, ny_start, ny_end, ny_tz):
                    stats.ifvg_pending_expired += 1
                    pending_entry = None
                elif use_sub_bars:
                    sub_bars = sub_bar_lookup.get(timestamp, _empty_sub)
                    if last_exit_time is not None:
                        sub_bars = sub_bars[sub_bars.index > last_exit_time]
                    pe_direction = SignalDirection(pending_entry.direction)
                    fill_info = self._find_entry_fill(sub_bars, pending_entry.entry_price, pe_direction)

                    # Market fallback: convert to market after N bars
                    if fill_info is None and market_fallback_after_bars > 0:
                        if i - pending_entry.created_bar >= market_fallback_after_bars:
                            fill_info = (timestamp, True)  # fill at bar open
                            _is_market_fallback = True
                        else:
                            _is_market_fallback = False
                    else:
                        _is_market_fallback = False

                    if fill_info is not None:
                        if _is_market_fallback:
                            stats.ifvg_market_fallback += 1
                        else:
                            stats.ifvg_filled_next_bar += 1
                        stats.entries += 1
                        entry_time, _ = fill_info
                        _record_entry_hour(stats, entry_time, ny_tz)
                        if _is_market_fallback:
                            # Market fill at bar open + slippage
                            if pe_direction == SignalDirection.LONG:
                                fill_price = opens[i] + slippage_points
                            else:
                                fill_price = opens[i] - slippage_points
                            # Recalculate SL/TP from actual fill price
                            if pe_direction == SignalDirection.LONG:
                                stop_loss_adj = fill_price - sl_fixed
                            else:
                                stop_loss_adj = fill_price + sl_fixed
                            # Recompute TP from fill price
                            targets = get_target_levels(
                                Bias(pending_entry.bias_value), daily_state.dol_levels, fill_price,
                            )
                            take_profit_adj = None
                            for target in targets:
                                tp_dist = abs(target.price - fill_price)
                                if tp_dist >= sl_fixed * min_rr:
                                    take_profit_adj = target.price
                                    break
                            if take_profit_adj is None:
                                if pe_direction == SignalDirection.LONG:
                                    take_profit_adj = fill_price + sl_fixed * fallback_rr
                                else:
                                    take_profit_adj = fill_price - sl_fixed * fallback_rr
                        else:
                            if pe_direction == SignalDirection.LONG:
                                fill_price = pending_entry.entry_price + slippage_points
                            else:
                                fill_price = pending_entry.entry_price - slippage_points
                            stop_loss_adj = pending_entry.stop_loss
                            take_profit_adj = pending_entry.take_profit

                        open_trade = Trade(
                            entry_time=entry_time,
                            exit_time=None,
                            direction=pe_direction,
                            instrument=instrument,
                            entry_price=fill_price,
                            exit_price=None,
                            stop_loss=stop_loss_adj,
                            take_profit=take_profit_adj,
                            contracts=pending_entry.contracts,
                            status=TradeStatus.OPEN,
                            commission=pending_entry.commission,
                            fvg_top=pending_entry.ifvg.top,
                            fvg_bottom=pending_entry.ifvg.bottom,
                            dol_swept=pending_entry.sweep_source,
                            bias=pending_entry.bias_value,
                            mss_price=pending_entry.mss_price,
                            ifvg_top=pending_entry.ifvg.top,
                            ifvg_bottom=pending_entry.ifvg.bottom,
                            entry_type="ifvg",
                        )
                        pending_entry.fvg_dict["traded"] = True
                        pending_entry = None

                        # Check exit on remaining sub-bars after entry
                        remaining = sub_bars[sub_bars.index > entry_time]
                        if not remaining.empty:
                            entry_bar_exit = self._find_exit_on_sub_bars(
                                remaining, open_trade, point_value, slippage_points,
                            )
                            if entry_bar_exit:
                                account.update_balance(entry_bar_exit.net_pnl)
                                trades.append(entry_bar_exit)
                                last_exit_time = entry_bar_exit.exit_time
                                open_trade = None
                                daily_state.trade_count += 1

            # Fill pending FVG retest limit order from prior bar
            if pending_retest is not None and open_trade is None:
                in_flatten = is_in_ny_session(timestamp, flatten_time, ny_end, ny_tz)
                if in_flatten or not is_in_ny_session(timestamp, ny_start, ny_end, ny_tz):
                    stats.fvg_retest_pending_expired += 1
                    pending_retest = None
                elif use_sub_bars:
                    sub_bars = sub_bar_lookup.get(timestamp, _empty_sub)
                    if last_exit_time is not None:
                        sub_bars = sub_bars[sub_bars.index > last_exit_time]
                    pr_direction = SignalDirection(pending_retest.direction)
                    fill_info = self._find_entry_fill(sub_bars, pending_retest.entry_price, pr_direction)

                    # Market fallback for retest orders too
                    if fill_info is None and market_fallback_after_bars > 0:
                        if i - pending_retest.created_bar >= market_fallback_after_bars:
                            fill_info = (timestamp, True)
                            _is_market_fallback = True
                        else:
                            _is_market_fallback = False
                    else:
                        _is_market_fallback = False

                    if fill_info is not None:
                        if _is_market_fallback:
                            stats.ifvg_market_fallback += 1
                        else:
                            stats.fvg_retest_filled_next_bar += 1
                        stats.fvg_retest_entries += 1
                        stats.entries += 1
                        entry_time, _ = fill_info
                        _record_entry_hour(stats, entry_time, ny_tz)
                        if _is_market_fallback:
                            if pr_direction == SignalDirection.LONG:
                                fill_price = opens[i] + slippage_points
                            else:
                                fill_price = opens[i] - slippage_points
                            if pr_direction == SignalDirection.LONG:
                                stop_loss_adj = fill_price - sl_fixed
                            else:
                                stop_loss_adj = fill_price + sl_fixed
                            targets = get_target_levels(
                                Bias(pending_retest.bias_value), daily_state.dol_levels, fill_price,
                            )
                            take_profit_adj = None
                            for target in targets:
                                tp_dist = abs(target.price - fill_price)
                                if tp_dist >= sl_fixed * min_rr:
                                    take_profit_adj = target.price
                                    break
                            if take_profit_adj is None:
                                if pr_direction == SignalDirection.LONG:
                                    take_profit_adj = fill_price + sl_fixed * fallback_rr
                                else:
                                    take_profit_adj = fill_price - sl_fixed * fallback_rr
                        else:
                            if pr_direction == SignalDirection.LONG:
                                fill_price = pending_retest.entry_price + slippage_points
                            else:
                                fill_price = pending_retest.entry_price - slippage_points
                            stop_loss_adj = pending_retest.stop_loss
                            take_profit_adj = pending_retest.take_profit

                        open_trade = Trade(
                            entry_time=entry_time,
                            exit_time=None,
                            direction=pr_direction,
                            instrument=instrument,
                            entry_price=fill_price,
                            exit_price=None,
                            stop_loss=stop_loss_adj,
                            take_profit=take_profit_adj,
                            contracts=pending_retest.contracts,
                            status=TradeStatus.OPEN,
                            commission=pending_retest.commission,
                            fvg_top=pending_retest.fvg_dict["top"],
                            fvg_bottom=pending_retest.fvg_dict["bottom"],
                            dol_swept=pending_retest.sweep_source,
                            bias=pending_retest.bias_value,
                            entry_type="fvg_retest",
                        )
                        pending_retest.fvg_dict["traded"] = True
                        pending_retest = None

                        # Check exit on remaining sub-bars after entry
                        remaining = sub_bars[sub_bars.index > entry_time]
                        if not remaining.empty:
                            entry_bar_exit = self._find_exit_on_sub_bars(
                                remaining, open_trade, point_value, slippage_points,
                            )
                            if entry_bar_exit:
                                account.update_balance(entry_bar_exit.net_pnl)
                                trades.append(entry_bar_exit)
                                last_exit_time = entry_bar_exit.exit_time
                                open_trade = None
                                daily_state.trade_count += 1

            # Step 1: Detect swings
            if i >= swing_lookback * 2:
                swing = detect_swing(highs, lows, i, data.index, lookback=swing_lookback)
                if swing is not None:
                    all_swings.append(swing)
                    classify_structure(all_swings)
                    # Add swing-based DOL levels during pre-market or until bias is set
                    if include_swing_dol and (
                        is_premarket(timestamp, ny_start, ny_tz)
                        or (daily_state.bias == Bias.NONE and not daily_state.both_sides_swept)
                    ):
                        daily_state.dol_levels = build_dol_levels(
                            daily_state.session_levels, all_swings, include_swing_dol=True,
                        )

            # Step 2: Detect FVGs
            if i >= 2:
                # Bullish FVG
                if lows[i] > highs[i - 2]:
                    stats.fvg_detected += 1
                    gap_size = lows[i] - highs[i - 2]
                    candle_2_range = highs[i - 1] - lows[i - 1]
                    if candle_2_range >= min_candle_range:
                        # Body ratio check on candle 2
                        passes_ratio, ratio = check_body_ratio(
                            opens[i - 1], closes[i - 1], highs[i - 1], lows[i - 1],
                            min_ratio=min_body_ratio,
                        )
                        if passes_ratio:
                            stats.fvg_passed_filters += 1
                            daily_state.active_fvgs.append({
                                "type": "bullish",
                                "top": lows[i],
                                "bottom": highs[i - 2],
                                "midpoint": (lows[i] + highs[i - 2]) / 2,
                                "gap_size": gap_size,
                                "candle_2_high": highs[i - 1],
                                "candle_2_low": lows[i - 1],
                                "formation_bar": i - 1,
                                "body_ratio": ratio,
                            })
                        else:
                            stats.fvg_filtered_by_body_ratio += 1
                    else:
                        stats.fvg_filtered_by_candle_range += 1

                # Bearish FVG
                if highs[i] < lows[i - 2]:
                    stats.fvg_detected += 1
                    gap_size = lows[i - 2] - highs[i]
                    candle_2_range = highs[i - 1] - lows[i - 1]
                    if candle_2_range >= min_candle_range:
                        passes_ratio, ratio = check_body_ratio(
                            opens[i - 1], closes[i - 1], highs[i - 1], lows[i - 1],
                            min_ratio=min_body_ratio,
                        )
                        if passes_ratio:
                            stats.fvg_passed_filters += 1
                            daily_state.active_fvgs.append({
                                "type": "bearish",
                                "top": lows[i - 2],
                                "bottom": highs[i],
                                "midpoint": (lows[i - 2] + highs[i]) / 2,
                                "gap_size": gap_size,
                                "candle_2_high": highs[i - 1],
                                "candle_2_low": lows[i - 1],
                                "formation_bar": i - 1,
                                "body_ratio": ratio,
                            })
                        else:
                            stats.fvg_filtered_by_body_ratio += 1
                    else:
                        stats.fvg_filtered_by_candle_range += 1

            # Skip non-NY-session bars for trading logic
            if not is_in_ny_session(timestamp, ny_start, ny_end, ny_tz):
                # Still update FVG fill status outside NY
                daily_state.active_fvgs = self._update_blastoise_fvg_fills(
                    daily_state.active_fvgs, closes, i, daily_state.bias,
                )
                equity_curve.append(account.current_balance)
                equity_timestamps.append(timestamp)
                continue

            # Both sides swept, no more trades today
            if daily_state.both_sides_swept:
                equity_curve.append(account.current_balance)
                equity_timestamps.append(timestamp)
                continue

            # Step 3: DOL sweep detection
            if daily_state.bias == Bias.NONE and not daily_state.both_sides_swept:
                if pending_sweep is None:
                    # Sort DOL levels by proximity to current price (nearest first)
                    mid_price = (highs[i] + lows[i]) / 2
                    daily_state.dol_levels.sort(
                        key=lambda lvl: abs(lvl.price - mid_price),
                    )
                    sweep_event = check_sweep(
                        daily_state.dol_levels, highs[i], lows[i], i, timestamp,
                    )
                    if sweep_event is not None:
                        stats.sweep_detected += 1
                        pending_sweep = sweep_event
                else:
                    # Pending sweep confirmation or timeout
                    sweep_age = i - pending_sweep.sweep_bar
                    if sweep_age > sweep_timeout_bars:
                        # Timed out, un-mark and abandon
                        pending_sweep.level.swept = False
                        pending_sweep.level.sweep_bar = None
                        pending_sweep = None
                        stats.sweep_timed_out += 1
                    elif confirm_sweep(pending_sweep, highs[i], lows[i], closes[i], i, confirmation_bars):
                        daily_state.bias = determine_bias(pending_sweep)
                        daily_state.sweep_events.append(pending_sweep)
                        pending_sweep = None
                        stats.sweep_confirmed += 1
                        # Only confirmed sweeps count for both-sides check
                        if check_both_sides_swept(daily_state.dol_levels):
                            daily_state.both_sides_swept = True
                            stats.both_sides_killed += 1
                        # Auto-MSS from sweep confirmation
                        elif auto_mss_on_confirm and daily_state.mss_event is None:
                            synthetic_swing = SwingPoint(
                                price=closes[i],
                                timestamp=timestamp,
                                bar_index=i,
                                swing_type=(
                                    SwingType.SWING_HIGH
                                    if daily_state.bias == Bias.BULLISH
                                    else SwingType.SWING_LOW
                                ),
                            )
                            daily_state.mss_event = MSSEvent(
                                bias=daily_state.bias,
                                break_price=closes[i],
                                break_bar=i,
                                break_timestamp=timestamp,
                                broken_swing=synthetic_swing,
                            )
                            stats.mss_auto_from_sweep += 1

            # Step 4: MSS detection
            if daily_state.bias != Bias.NONE and daily_state.mss_event is None:
                mss = check_mss(closes[i], i, timestamp, daily_state.bias, all_swings)
                if mss is not None:
                    daily_state.mss_event = mss
                    stats.mss_triggered += 1

            # Step 4b: Reset stale MSS
            if (
                daily_state.mss_event is not None
                and open_trade is None
                and pending_entry is None
                and daily_state.mss_reset_count < max_mss_resets
                and i - daily_state.mss_event.break_bar > stale_mss_bars
            ):
                daily_state.mss_event = None
                daily_state.mss_reset_count += 1
                stats.mss_stale_reset += 1

            # Step 5: IFVG entry (must run before FVG fill update)
            in_flatten_window = is_in_ny_session(timestamp, flatten_time, ny_end, ny_tz)

            # Late-session entry cutoff
            _past_entry_cutoff = False
            if last_entry_hour > 0:
                try:
                    _et_tz = pytz.timezone(ny_tz)
                    if timestamp.tzinfo is None:
                        _et_now = pytz.utc.localize(timestamp.to_pydatetime()).astimezone(_et_tz)
                    else:
                        _et_now = timestamp.to_pydatetime().astimezone(_et_tz)
                    if _et_now.hour >= last_entry_hour:
                        _past_entry_cutoff = True
                except Exception:
                    pass

            _can_detect_ifvg = (
                allow_ifvg
                and daily_state.mss_event is not None
                and open_trade is None
                and pending_entry is None
                and daily_state.trade_count < max_trades
                and i >= 3
                and not in_flatten_window
                and not _past_entry_cutoff
            )

            if _can_detect_ifvg and use_sub_bars:
                # Sub-bar IFVG detection
                sub_bars = sub_bar_lookup.get(timestamp, _empty_sub)
                if last_exit_time is not None:
                    sub_bars = sub_bars[sub_bars.index > last_exit_time]

                _sb_closes = sub_bars["Close"].values if not sub_bars.empty else np.array([])

                for j in range(len(_sb_closes)):
                    sb_close = _sb_closes[j]

                    # Check each active FVG for IFVG break-through on this sub-bar
                    best_ifvg: IFVGZone | None = None
                    best_fvg: dict | None = None
                    for fvg in daily_state.active_fvgs:
                        if i <= fvg["formation_bar"] + 1:
                            continue
                        if fvg.get("traded"):
                            continue
                        ifvg = check_ifvg(fvg, sb_close, i, daily_state.bias)
                        if ifvg is not None:
                            if best_ifvg is None or fvg["formation_bar"] > best_fvg["formation_bar"]:
                                best_ifvg = ifvg
                                best_fvg = fvg

                    if best_ifvg is None:
                        continue

                    stats.ifvg_detected += 1
                    # IFVG detected at sub-bar j, build entry params
                    direction = (
                        SignalDirection.LONG
                        if best_ifvg.entry_type == "bullish_ifvg"
                        else SignalDirection.SHORT
                    )
                    if ifvg_entry_mode == "limit_midpoint":
                        entry_price = (best_ifvg.top + best_ifvg.bottom) / 2
                    elif ifvg_entry_mode == "market_on_break":
                        entry_price = sb_close
                    else:  # "limit_edge"
                        entry_price = best_ifvg.top if direction == SignalDirection.LONG else best_ifvg.bottom
                    if direction == SignalDirection.LONG:
                        stop_loss = entry_price - sl_fixed
                    else:
                        stop_loss = entry_price + sl_fixed

                    targets = get_target_levels(
                        daily_state.bias, daily_state.dol_levels, entry_price,
                    )
                    take_profit = None
                    for target in targets:
                        tp_distance = abs(target.price - entry_price)
                        if tp_distance >= sl_fixed * min_rr:
                            take_profit = target.price
                            break
                    if take_profit is None:
                        if direction == SignalDirection.LONG:
                            take_profit = entry_price + sl_fixed * fallback_rr
                        else:
                            take_profit = entry_price - sl_fixed * fallback_rr

                    rule_check = self.prop_rules.can_trade(account)
                    if not rule_check.allowed:
                        break
                    pos = self.position_sizer.calculate(instrument, entry_price, stop_loss)
                    contract_check = self.prop_rules.check_contracts(pos.contracts)
                    if not contract_check.allowed or pos.contracts <= 0:
                        break

                    commission = self.commission_per_contract * pos.contracts
                    sweep_source = ""
                    if daily_state.sweep_events:
                        sweep_source = daily_state.sweep_events[0].level.source

                    # Check remaining sub-bars j+1... for limit fill
                    remaining = sub_bars.iloc[j + 1:]
                    fill_info = self._find_entry_fill(remaining, entry_price, direction)

                    if fill_info is not None:
                        # Same-bar fill
                        stats.ifvg_filled_same_bar += 1
                        stats.entries += 1
                        entry_time, _ = fill_info
                        _record_entry_hour(stats, entry_time, ny_tz)
                        if direction == SignalDirection.LONG:
                            fill_price = entry_price + slippage_points
                        else:
                            fill_price = entry_price - slippage_points

                        open_trade = Trade(
                            entry_time=entry_time,
                            exit_time=None,
                            direction=direction,
                            instrument=instrument,
                            entry_price=fill_price,
                            exit_price=None,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            contracts=pos.contracts,
                            status=TradeStatus.OPEN,
                            commission=commission,
                            fvg_top=best_ifvg.top,
                            fvg_bottom=best_ifvg.bottom,
                            dol_swept=sweep_source,
                            bias=daily_state.bias.value,
                            mss_price=daily_state.mss_event.break_price,
                            ifvg_top=best_ifvg.top,
                            ifvg_bottom=best_ifvg.bottom,
                            entry_type="ifvg",
                        )
                        best_fvg["traded"] = True

                        # Check exit on remaining sub-bars after fill
                        post_fill = sub_bars[sub_bars.index > entry_time]
                        if not post_fill.empty:
                            entry_bar_exit = self._find_exit_on_sub_bars(
                                post_fill, open_trade, point_value, slippage_points,
                            )
                            if entry_bar_exit:
                                account.update_balance(entry_bar_exit.net_pnl)
                                trades.append(entry_bar_exit)
                                last_exit_time = entry_bar_exit.exit_time
                                open_trade = None
                                daily_state.trade_count += 1
                        break
                    else:
                        # No fill this bar, store as pending entry
                        pending_entry = PendingEntry(
                            direction=direction.value,
                            entry_price=entry_price,
                            stop_loss=stop_loss,
                            take_profit=take_profit,
                            contracts=pos.contracts,
                            commission=commission,
                            ifvg=best_ifvg,
                            fvg_dict=best_fvg,
                            sweep_source=sweep_source,
                            mss_price=daily_state.mss_event.break_price,
                            bias_value=daily_state.bias.value,
                            created_bar=i,
                        )
                        break

            elif _can_detect_ifvg and not use_sub_bars:
                # Non-sub-bar fallback: detect IFVG on 5m close
                best_ifvg: IFVGZone | None = None
                best_fvg: dict | None = None
                for fvg in daily_state.active_fvgs:
                    if i <= fvg["formation_bar"] + 1:
                        continue
                    if fvg.get("traded"):
                        continue
                    ifvg = check_ifvg(fvg, closes[i], i, daily_state.bias)
                    if ifvg is not None:
                        if best_ifvg is None or fvg["formation_bar"] > best_fvg["formation_bar"]:
                            best_ifvg = ifvg
                            best_fvg = fvg

                if best_ifvg is not None:
                    stats.ifvg_detected += 1
                    direction = (
                        SignalDirection.LONG
                        if best_ifvg.entry_type == "bullish_ifvg"
                        else SignalDirection.SHORT
                    )
                    if ifvg_entry_mode == "limit_midpoint":
                        entry_price = (best_ifvg.top + best_ifvg.bottom) / 2
                    elif ifvg_entry_mode == "market_on_break":
                        entry_price = closes[i]
                    else:  # "limit_edge"
                        entry_price = best_ifvg.top if direction == SignalDirection.LONG else best_ifvg.bottom
                    if direction == SignalDirection.LONG:
                        stop_loss = entry_price - sl_fixed
                    else:
                        stop_loss = entry_price + sl_fixed

                    targets = get_target_levels(
                        daily_state.bias, daily_state.dol_levels, entry_price,
                    )
                    take_profit = None
                    for target in targets:
                        tp_distance = abs(target.price - entry_price)
                        if tp_distance >= sl_fixed * min_rr:
                            take_profit = target.price
                            break
                    if take_profit is None:
                        if direction == SignalDirection.LONG:
                            take_profit = entry_price + sl_fixed * fallback_rr
                        else:
                            take_profit = entry_price - sl_fixed * fallback_rr

                    rule_check = self.prop_rules.can_trade(account)
                    if rule_check.allowed:
                        pos = self.position_sizer.calculate(instrument, entry_price, stop_loss)
                        contract_check = self.prop_rules.check_contracts(pos.contracts)

                        if contract_check.allowed and pos.contracts > 0:
                            stats.entries += 1
                            _record_entry_hour(stats, timestamp, ny_tz)
                            commission = self.commission_per_contract * pos.contracts
                            sweep_source = ""
                            if daily_state.sweep_events:
                                sweep_source = daily_state.sweep_events[0].level.source

                            if direction == SignalDirection.LONG:
                                fill_price = entry_price + slippage_points
                            else:
                                fill_price = entry_price - slippage_points

                            open_trade = Trade(
                                entry_time=timestamp,
                                exit_time=None,
                                direction=direction,
                                instrument=instrument,
                                entry_price=fill_price,
                                exit_price=None,
                                stop_loss=stop_loss,
                                take_profit=take_profit,
                                contracts=pos.contracts,
                                status=TradeStatus.OPEN,
                                commission=commission,
                                fvg_top=best_ifvg.top,
                                fvg_bottom=best_ifvg.bottom,
                                dol_swept=sweep_source,
                                bias=daily_state.bias.value,
                                mss_price=daily_state.mss_event.break_price,
                                ifvg_top=best_ifvg.top,
                                ifvg_bottom=best_ifvg.bottom,
                                entry_type="ifvg",
                            )
                            best_fvg["traded"] = True

                            entry_bar_exit = self._check_exit(
                                open_trade, bar, timestamp, point_value, slippage_points,
                            )
                            if entry_bar_exit:
                                account.update_balance(entry_bar_exit.net_pnl)
                                trades.append(entry_bar_exit)
                                last_exit_time = entry_bar_exit.exit_time
                                open_trade = None
                                daily_state.trade_count += 1

            # Step 5b: FVG retest entry
            _can_detect_retest = (
                allow_fvg_retest
                and daily_state.bias != Bias.NONE
                and daily_state.mss_event is not None
                and open_trade is None
                and pending_retest is None
                and daily_state.trade_count < max_trades
                and i >= 3
                and not in_flatten_window
                and not _past_entry_cutoff
            )

            if _can_detect_retest and use_sub_bars:
                # Sub-bar FVG retest detection
                sub_bars_rt = sub_bar_lookup.get(timestamp, _empty_sub)
                if last_exit_time is not None:
                    sub_bars_rt = sub_bars_rt[sub_bars_rt.index > last_exit_time]

                # Check each bias-aligned FVG for retest on the 5m bar summary
                best_retest_fvg: dict | None = None
                for fvg in daily_state.active_fvgs:
                    if i <= fvg["formation_bar"] + 1:
                        continue
                    if fvg.get("traded"):
                        continue
                    # Only bias-aligned FVGs
                    if daily_state.bias == Bias.BULLISH and fvg["type"] != "bullish":
                        continue
                    if daily_state.bias == Bias.BEARISH and fvg["type"] != "bearish":
                        continue
                    # Retest check: wick into zone with close holding + bounce confirmation
                    if fvg["type"] == "bullish":
                        if lows[i] <= fvg["top"] and closes[i] > fvg["bottom"] and closes[i] > opens[i]:
                            if best_retest_fvg is None or fvg["formation_bar"] > best_retest_fvg["formation_bar"]:
                                best_retest_fvg = fvg
                    else:  # bearish
                        if highs[i] >= fvg["bottom"] and closes[i] < fvg["top"] and closes[i] < opens[i]:
                            if best_retest_fvg is None or fvg["formation_bar"] > best_retest_fvg["formation_bar"]:
                                best_retest_fvg = fvg

                if best_retest_fvg is not None:
                    stats.fvg_retest_detected += 1
                    if daily_state.bias == Bias.BULLISH:
                        rt_direction = SignalDirection.LONG
                        if fvg_retest_level == "midpoint":
                            rt_entry = (best_retest_fvg["top"] + best_retest_fvg["bottom"]) / 2
                        else:
                            rt_entry = best_retest_fvg["top"]
                        rt_sl = rt_entry - sl_fixed
                    else:
                        rt_direction = SignalDirection.SHORT
                        if fvg_retest_level == "midpoint":
                            rt_entry = (best_retest_fvg["top"] + best_retest_fvg["bottom"]) / 2
                        else:
                            rt_entry = best_retest_fvg["bottom"]
                        rt_sl = rt_entry + sl_fixed

                    targets = get_target_levels(
                        daily_state.bias, daily_state.dol_levels, rt_entry,
                    )
                    rt_tp = None
                    for target in targets:
                        tp_dist = abs(target.price - rt_entry)
                        if tp_dist >= sl_fixed * min_rr:
                            rt_tp = target.price
                            break
                    if rt_tp is None:
                        if rt_direction == SignalDirection.LONG:
                            rt_tp = rt_entry + sl_fixed * fallback_rr
                        else:
                            rt_tp = rt_entry - sl_fixed * fallback_rr

                    rule_check = self.prop_rules.can_trade(account)
                    if rule_check.allowed:
                        pos = self.position_sizer.calculate(instrument, rt_entry, rt_sl)
                        contract_check = self.prop_rules.check_contracts(pos.contracts)
                        if contract_check.allowed and pos.contracts > 0:
                            commission = self.commission_per_contract * pos.contracts
                            sweep_source = ""
                            if daily_state.sweep_events:
                                sweep_source = daily_state.sweep_events[0].level.source

                            fill_info = self._find_entry_fill(sub_bars_rt, rt_entry, rt_direction)
                            if fill_info is not None:
                                stats.fvg_retest_filled_same_bar += 1
                                stats.fvg_retest_entries += 1
                                stats.entries += 1
                                entry_time, _ = fill_info
                                _record_entry_hour(stats, entry_time, ny_tz)
                                if rt_direction == SignalDirection.LONG:
                                    fill_price = rt_entry + slippage_points
                                else:
                                    fill_price = rt_entry - slippage_points

                                open_trade = Trade(
                                    entry_time=entry_time,
                                    exit_time=None,
                                    direction=rt_direction,
                                    instrument=instrument,
                                    entry_price=fill_price,
                                    exit_price=None,
                                    stop_loss=rt_sl,
                                    take_profit=rt_tp,
                                    contracts=pos.contracts,
                                    status=TradeStatus.OPEN,
                                    commission=commission,
                                    fvg_top=best_retest_fvg["top"],
                                    fvg_bottom=best_retest_fvg["bottom"],
                                    dol_swept=sweep_source,
                                    bias=daily_state.bias.value,
                                    entry_type="fvg_retest",
                                )
                                best_retest_fvg["traded"] = True

                                post_fill = sub_bars_rt[sub_bars_rt.index > entry_time]
                                if not post_fill.empty:
                                    entry_bar_exit = self._find_exit_on_sub_bars(
                                        post_fill, open_trade, point_value, slippage_points,
                                    )
                                    if entry_bar_exit:
                                        account.update_balance(entry_bar_exit.net_pnl)
                                        trades.append(entry_bar_exit)
                                        last_exit_time = entry_bar_exit.exit_time
                                        open_trade = None
                                        daily_state.trade_count += 1
                            else:
                                # No sub-bar fill, store as pending retest
                                pending_retest = PendingRetestEntry(
                                    direction=rt_direction.value,
                                    entry_price=rt_entry,
                                    stop_loss=rt_sl,
                                    take_profit=rt_tp,
                                    contracts=pos.contracts,
                                    commission=commission,
                                    fvg_dict=best_retest_fvg,
                                    sweep_source=sweep_source,
                                    bias_value=daily_state.bias.value,
                                    created_bar=i,
                                )

            elif _can_detect_retest and not use_sub_bars:
                # Non-sub-bar FVG retest detection on 5m close
                best_retest_fvg: dict | None = None
                for fvg in daily_state.active_fvgs:
                    if i <= fvg["formation_bar"] + 1:
                        continue
                    if fvg.get("traded"):
                        continue
                    if daily_state.bias == Bias.BULLISH and fvg["type"] != "bullish":
                        continue
                    if daily_state.bias == Bias.BEARISH and fvg["type"] != "bearish":
                        continue
                    # Bounce confirmation: close must be in trade direction
                    if fvg["type"] == "bullish":
                        if lows[i] <= fvg["top"] and closes[i] > fvg["bottom"] and closes[i] > opens[i]:
                            if best_retest_fvg is None or fvg["formation_bar"] > best_retest_fvg["formation_bar"]:
                                best_retest_fvg = fvg
                    else:
                        if highs[i] >= fvg["bottom"] and closes[i] < fvg["top"] and closes[i] < opens[i]:
                            if best_retest_fvg is None or fvg["formation_bar"] > best_retest_fvg["formation_bar"]:
                                best_retest_fvg = fvg

                if best_retest_fvg is not None:
                    stats.fvg_retest_detected += 1
                    if daily_state.bias == Bias.BULLISH:
                        rt_direction = SignalDirection.LONG
                        if fvg_retest_level == "midpoint":
                            rt_entry = (best_retest_fvg["top"] + best_retest_fvg["bottom"]) / 2
                        else:
                            rt_entry = best_retest_fvg["top"]
                        rt_sl = rt_entry - sl_fixed
                    else:
                        rt_direction = SignalDirection.SHORT
                        if fvg_retest_level == "midpoint":
                            rt_entry = (best_retest_fvg["top"] + best_retest_fvg["bottom"]) / 2
                        else:
                            rt_entry = best_retest_fvg["bottom"]
                        rt_sl = rt_entry + sl_fixed

                    targets = get_target_levels(
                        daily_state.bias, daily_state.dol_levels, rt_entry,
                    )
                    rt_tp = None
                    for target in targets:
                        tp_dist = abs(target.price - rt_entry)
                        if tp_dist >= sl_fixed * min_rr:
                            rt_tp = target.price
                            break
                    if rt_tp is None:
                        if rt_direction == SignalDirection.LONG:
                            rt_tp = rt_entry + sl_fixed * fallback_rr
                        else:
                            rt_tp = rt_entry - sl_fixed * fallback_rr

                    rule_check = self.prop_rules.can_trade(account)
                    if rule_check.allowed:
                        pos = self.position_sizer.calculate(instrument, rt_entry, rt_sl)
                        contract_check = self.prop_rules.check_contracts(pos.contracts)
                        if contract_check.allowed and pos.contracts > 0:
                            stats.fvg_retest_entries += 1
                            stats.entries += 1
                            _record_entry_hour(stats, timestamp, ny_tz)
                            commission = self.commission_per_contract * pos.contracts
                            sweep_source = ""
                            if daily_state.sweep_events:
                                sweep_source = daily_state.sweep_events[0].level.source

                            if rt_direction == SignalDirection.LONG:
                                fill_price = rt_entry + slippage_points
                            else:
                                fill_price = rt_entry - slippage_points

                            open_trade = Trade(
                                entry_time=timestamp,
                                exit_time=None,
                                direction=rt_direction,
                                instrument=instrument,
                                entry_price=fill_price,
                                exit_price=None,
                                stop_loss=rt_sl,
                                take_profit=rt_tp,
                                contracts=pos.contracts,
                                status=TradeStatus.OPEN,
                                commission=commission,
                                fvg_top=best_retest_fvg["top"],
                                fvg_bottom=best_retest_fvg["bottom"],
                                dol_swept=sweep_source,
                                bias=daily_state.bias.value,
                                entry_type="fvg_retest",
                            )
                            best_retest_fvg["traded"] = True

                            entry_bar_exit = self._check_exit(
                                open_trade, bar, timestamp, point_value, slippage_points,
                            )
                            if entry_bar_exit:
                                account.update_balance(entry_bar_exit.net_pnl)
                                trades.append(entry_bar_exit)
                                last_exit_time = entry_bar_exit.exit_time
                                open_trade = None
                                daily_state.trade_count += 1

            # Update FVG fill status (after IFVG + retest check)
            daily_state.active_fvgs = self._update_blastoise_fvg_fills(
                daily_state.active_fvgs, closes, i, daily_state.bias,
            )

            equity_curve.append(account.current_balance)
            equity_timestamps.append(timestamp)

        if progress_callback:
            progress_callback(len(data), len(data), data.index[-1])

        # Count last day's trades
        if daily_state is not None and daily_state.trade_count > 0:
            stats.days_with_trades += 1

        # Close any remaining open trade at last bar
        if open_trade:
            last_bar = data.iloc[-1]
            open_trade = self._close_trade(
                open_trade, last_bar["Close"], data.index[-1],
                TradeStatus.CLOSED_FLATTEN, point_value, slippage_points,
            )
            account.update_balance(open_trade.net_pnl)
            trades.append(open_trade)

        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            equity_timestamps=equity_timestamps,
            starting_balance=self.prop_rules.starting_balance,
            ending_balance=account.current_balance,
            instrument=instrument,
            timeframe=self.strategy_config.get("timeframe", {}).get("primary", "5m"),
            data_start=data.index[0],
            data_end=data.index[-1],
            pipeline_stats=stats,
        )

    @staticmethod
    def _update_blastoise_fvg_fills(
        active_fvgs: list[dict],
        closes: np.ndarray,
        i: int,
        bias: Bias = Bias.NONE,
    ) -> list[dict]:
        """Remove FVGs that have been closed through (filled).

        Preserves opposite-type FVGs when bias is set because they
        are IFVG entry candidates. When bias is NONE, preserves all.
        """
        if bias == Bias.NONE:
            return active_fvgs
        surviving = []
        for fvg in active_fvgs:
            if i <= fvg["formation_bar"] + 1:
                surviving.append(fvg)
                continue
            # Preserve IFVG candidates: opposite-type FVGs when bias is set
            if bias == Bias.BULLISH and fvg["type"] == "bearish":
                surviving.append(fvg)
                continue
            if bias == Bias.BEARISH and fvg["type"] == "bullish":
                surviving.append(fvg)
                continue
            filled = False
            if fvg["type"] == "bullish":
                if closes[i] <= fvg["bottom"]:
                    filled = True
            else:
                if closes[i] >= fvg["top"]:
                    filled = True
            if not filled:
                surviving.append(fvg)
        return surviving
