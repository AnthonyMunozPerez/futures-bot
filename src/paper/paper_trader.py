"""Live paper trading engine.

Polls live data, detects FVGs, executes simulated trades,
and tracks P&L. Designed to run continuously during trading hours.
"""

import logging
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from src.broker.base import Broker, OrderResult, PositionStatus
from src.broker.simulated import SimulatedBroker
from src.data.feed import DataFeed
from src.strategy.signals import SignalGenerator, TradeSignal, SignalDirection
from src.strategy.trend_detector import TrendDetector, TrendDirection
from src.risk.position_sizer import PositionSizer
from src.risk.prop_firm_rules import PropFirmRules, AccountState
from src.charting.visualizer import plot_backtest_trades
from src.alerts.desktop import DesktopAlert
from src.backtest.engine import Trade, TradeStatus

logger = logging.getLogger(__name__)

ET = ZoneInfo("US/Eastern")


class PaperTrader:
    """Simulates live trading with paper money."""

    def __init__(
        self,
        strategy_config: dict,
        risk_config: dict,
        broker: Broker | None = None,
        db_path: str = "output/paper_trades.db",
        feed=None,
    ):
        if feed is None:
            raise ValueError("A DataFeed instance is required (e.g. IBDataFeed for live trading)")
        self.feed = feed
        self.signal_gen = SignalGenerator(strategy_config)
        self.position_sizer = PositionSizer(risk_config, strategy_config)
        self.prop_rules = PropFirmRules(risk_config)
        self.strategy_config = strategy_config
        self.instruments = strategy_config.get("instruments", {})
        self.broker = broker or SimulatedBroker()
        self.trend_detector = TrendDetector(feed=self.feed)
        self.desktop = DesktopAlert(enabled=True)
        self.require_htf_bias = strategy_config.get("filters", {}).get("require_htf_bias", False)

        self.account = self.prop_rules.create_account_state()
        self._live_chart = None
        self.open_trade: Trade | None = None
        self.closed_trades: list[Trade] = []
        self.daily_trade_count = 0
        self.current_day = None
        self._last_update_time: float = 0
        self._update_interval_seconds = 60  # 1 min between P&L updates
        self._running_net_pnl: float = 0

        # SQLite for persistence
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_time TEXT,
                exit_time TEXT,
                direction TEXT,
                instrument TEXT,
                entry_price REAL,
                exit_price REAL,
                stop_loss REAL,
                take_profit REAL,
                contracts INTEGER,
                status TEXT,
                pnl REAL,
                commission REAL,
                net_pnl REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS daily_summary (
                date TEXT PRIMARY KEY,
                trades INTEGER,
                wins INTEGER,
                losses INTEGER,
                net_pnl REAL,
                max_drawdown REAL,
                ending_balance REAL
            )
        """)
        conn.commit()
        conn.close()

    def run(
        self,
        instrument: str = "MNQ",
        interval: str = "5m",
        poll_seconds: int = 60,
        alert_callbacks: list | None = None,
        live_chart: bool = False,
    ):
        """Main paper trading loop.

        Args:
            instrument: "MNQ" or "MES"
            interval: Candle interval for analysis
            poll_seconds: Seconds between data polls
            alert_callbacks: List of alert objects with send_signal() method
            live_chart: If True, open a live-updating matplotlib chart window
        """
        spec = self.instruments.get(instrument, {})
        point_value = spec.get("point_value", 2.0)
        tick_size = spec.get("tick_size", 0.25)
        slippage_ticks = 1
        slippage_points = slippage_ticks * tick_size

        # Initialize live chart if requested
        self._live_chart = None
        if live_chart:
            from src.charting.live_chart import LiveChart
            self._live_chart = LiveChart(instrument)
            logger.info("Live chart enabled — matplotlib window will open on first tick")

        logger.info(f"Paper trading started: {instrument} on {interval} candles")
        logger.info(f"Polling every {poll_seconds}s | Balance: ${self.account.current_balance:,.2f}")

        try:
            while True:
                try:
                    self._tick(
                        instrument, interval, point_value,
                        slippage_points, alert_callbacks,
                    )
                except Exception as e:
                    logger.error(f"Error in trading loop: {e}")

                if self._live_chart is not None:
                    import matplotlib.pyplot as plt
                    plt.pause(poll_seconds)
                else:
                    time.sleep(poll_seconds)

        except KeyboardInterrupt:
            logger.info("Paper trading stopped by user")
            if self._live_chart is not None:
                self._live_chart.close()
            self._print_session_summary()

    def _tick(
        self,
        instrument: str,
        interval: str,
        point_value: float,
        slippage_points: float,
        alert_callbacks: list | None,
    ):
        """Single iteration of the trading loop."""
        # Fetch latest candles
        data = self.feed.get_latest_candles(instrument, interval, count=200)
        if data.empty:
            return

        # Update live chart if enabled
        if self._live_chart is not None:
            try:
                from src.strategy.fvg_detector import detect_fvgs, update_fvg_fill_status
                fvgs = detect_fvgs(data)
                fvgs = update_fvg_fill_status(fvgs, data)
                self._live_chart.update(data, fvgs, self.open_trade)
            except Exception as e:
                logger.debug("Live chart update failed: %s", e)

        now = datetime.now(ET)
        today = now.strftime("%Y-%m-%d")

        # Daily reset
        if today != self.current_day:
            if self.current_day:
                self._save_daily_summary()
            self.current_day = today
            self.account.new_day(today)
            self.daily_trade_count = 0
            logger.info(f"--- New trading day: {today} ---")

        latest_bar = data.iloc[-1]
        latest_time = data.index[-1]

        # Check flatten
        if self.open_trade and self.prop_rules.should_flatten(now):
            result = self.broker.close_position(exit_price=float(latest_bar["Close"]))
            if result.success:
                self._close_position(result.fill_price, latest_time, TradeStatus.CLOSED_FLATTEN, point_value, slippage_points=0, instrument=instrument)
            return

        # Sync position — broker checks SL/TP (sim) or polls exchange (live)
        if self.open_trade:
            status = self.broker.sync_position(latest_bar=latest_bar)
            if not status.is_open:
                exit_price = status.exit_price
                if exit_price is None:
                    exit_price = float(latest_bar["Close"])
                    logger.warning("Exit price unknown — using latest bar close: %.2f", exit_price)
                self._close_position(
                    exit_price, latest_time,
                    status.exit_reason or TradeStatus.CLOSED_FLATTEN,
                    point_value, slippage_points=0, instrument=instrument,
                )
            elif status.is_open:
                # Send periodic P&L update (fall back to candle close if no streaming data)
                self._maybe_send_position_update(instrument, point_value, latest_bar=latest_bar)

        # Look for new signals
        if self.open_trade is None:
            rule_check = self.prop_rules.can_trade(self.account)
            if not rule_check.allowed:
                return

            # Get 4H trend for filtering
            trend = None
            if self.require_htf_bias:
                trend = self.trend_detector.get_trend(instrument)
                logger.info("4H trend: %s", trend.value)

            signals = self.signal_gen.generate_signals(
                data, instrument, self.daily_trade_count,
                trend_direction=trend, live_mode=True,
            )
            if not signals:
                latest_close = float(data.iloc[-1]["Close"])
                logger.info("[%s] %s @ %s — No signal", now.strftime("%H:%M ET"), instrument, f"{latest_close:,.2f}")
                return
            if signals:
                signal = signals[-1]  # Most recent
                pos = self.position_sizer.calculate(instrument, signal.entry_price, signal.stop_loss)

                if pos.contracts > 0:
                    commission = 3.50 * pos.contracts * 2
                    result = self.broker.open_position(signal, pos.contracts, commission)

                    if result.success:
                        entry = result.fill_price

                        self.open_trade = Trade(
                            entry_time=latest_time,
                            exit_time=None,
                            direction=signal.direction,
                            instrument=instrument,
                            entry_price=entry,
                            exit_price=None,
                            stop_loss=signal.stop_loss,
                            take_profit=signal.take_profit,
                            contracts=pos.contracts,
                            status=TradeStatus.OPEN,
                            commission=commission,
                            fvg_top=signal.fvg_top,
                            fvg_bottom=signal.fvg_bottom,
                        )

                        direction = "LONG" if signal.direction == SignalDirection.LONG else "SHORT"
                        if signal.direction == SignalDirection.LONG:
                            actual_sl_dist = entry - signal.stop_loss
                            actual_tp_dist = signal.take_profit - entry
                        else:
                            actual_sl_dist = signal.stop_loss - entry
                            actual_tp_dist = entry - signal.take_profit
                        sl_dollars = actual_sl_dist * point_value * pos.contracts
                        tp_dollars = actual_tp_dist * point_value * pos.contracts
                        rr = actual_tp_dist / actual_sl_dist if actual_sl_dist > 0 else 0
                        entry_et = datetime.now(ET).strftime("%H:%M ET")
                        logger.info("")
                        logger.info("=" * 48)
                        logger.info("  ENTERED — %s %s", direction, instrument)
                        logger.info("  Entry:  %s @ %s", f"{entry:,.2f}", entry_et)
                        logger.info("  SL:     %s  (risk: -$%.2f)", f"{signal.stop_loss:,.2f}", sl_dollars)
                        logger.info("  TP:     %s  (reward: +$%.2f)", f"{signal.take_profit:,.2f}", tp_dollars)
                        logger.info("  R:R     1:%.2f  |  %d contract%s", rr, pos.contracts, "s" if pos.contracts != 1 else "")
                        logger.info("=" * 48)
                        logger.info("")

                        # Send alerts
                        if alert_callbacks:
                            chart_path = plot_backtest_trades(
                                data, self.closed_trades + ([self.open_trade] if self.open_trade else []),
                                instrument=instrument,
                            )
                            for alert in alert_callbacks:
                                try:
                                    alert.send_signal(signal, pos.contracts, pos.total_risk, chart_path=chart_path)
                                except Exception as e:
                                    logger.error(f"Alert failed: {e}")

    def _close_position(self, exit_price: float, exit_time, status: TradeStatus, point_value: float, slippage_points: float, instrument: str = "MNQ"):
        """Close the open paper trade."""
        trade = self.open_trade
        if trade.direction == SignalDirection.LONG:
            fill = exit_price - slippage_points
            pnl_points = fill - trade.entry_price
        else:
            fill = exit_price + slippage_points
            pnl_points = trade.entry_price - fill

        pnl = pnl_points * point_value * trade.contracts
        net_pnl = pnl - trade.commission

        trade.exit_price = fill
        trade.exit_time = exit_time
        trade.status = status
        trade.pnl = pnl
        trade.net_pnl = net_pnl

        self.account.update_balance(net_pnl)
        self.daily_trade_count += 1
        self._running_net_pnl += net_pnl
        self.closed_trades.append(trade)
        self._save_trade(trade)

        status_str = "TP Hit" if status == TradeStatus.CLOSED_TP else "SL Hit" if status == TradeStatus.CLOSED_SL else "Flattened"
        direction = "LONG" if trade.direction == SignalDirection.LONG else "SHORT"
        entry_time_str = str(trade.entry_time)[:16] if trade.entry_time else "?"
        exit_time_str = str(exit_time)[:16] if exit_time else "?"

        # Calculate duration
        duration_min = 0
        if trade.entry_time and exit_time:
            try:
                duration_min = (pd.Timestamp(exit_time) - pd.Timestamp(trade.entry_time)).total_seconds() / 60
            except Exception:
                pass

        # Desktop notification
        self.desktop.send_trade_exit(
            instrument, direction, trade.entry_price, fill, net_pnl, duration_min, status_str,
        )

        # Trade journal
        self._append_trade_journal(trade, instrument, status_str, duration_min)

        # Rich console summary
        wins = sum(1 for t in self.closed_trades if t.net_pnl > 0)
        losses = len(self.closed_trades) - wins
        logger.info("")
        logger.info("=" * 48)
        logger.info("  TRADE CLOSED — %s %s", direction, instrument)
        logger.info("  Entry: %s @ %s | Exit: %s @ %s", f"{trade.entry_price:,.2f}", entry_time_str, f"{fill:,.2f}", exit_time_str)
        logger.info("  Duration: %d min | Status: %s", int(duration_min), status_str)
        logger.info("  P&L: $%+.2f (net: $%+.2f)", pnl, net_pnl)
        logger.info("  Running total: $%+.2f (%dW / %dL)", self._running_net_pnl, wins, losses)
        logger.info("=" * 48)
        logger.info("")

        self.open_trade = None

    def _save_trade(self, trade: Trade):
        """Persist trade to SQLite."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT INTO trades (entry_time, exit_time, direction, instrument, "
            "entry_price, exit_price, stop_loss, take_profit, contracts, status, "
            "pnl, commission, net_pnl) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                str(trade.entry_time), str(trade.exit_time),
                trade.direction.value, trade.instrument,
                trade.entry_price, trade.exit_price,
                trade.stop_loss, trade.take_profit,
                trade.contracts, trade.status.value,
                trade.pnl, trade.commission, trade.net_pnl,
            ),
        )
        conn.commit()
        conn.close()

    def _save_daily_summary(self):
        """Save daily performance summary to SQLite."""
        today_trades = [t for t in self.closed_trades if self.current_day and str(t.entry_time).startswith(self.current_day)]
        wins = sum(1 for t in today_trades if t.net_pnl > 0)
        losses = sum(1 for t in today_trades if t.net_pnl <= 0)
        net = sum(t.net_pnl for t in today_trades)

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO daily_summary VALUES (?,?,?,?,?,?,?)",
            (self.current_day, len(today_trades), wins, losses, net, 0, self.account.current_balance),
        )
        conn.commit()
        conn.close()

        logger.info(
            f"Daily Summary: {len(today_trades)} trades | "
            f"{wins} wins, {losses} losses | Net: ${net:+.2f}"
        )

    def _maybe_send_position_update(self, instrument: str, point_value: float, latest_bar=None):
        """Send a periodic P&L update notification if enough time has passed."""
        now = time.time()
        if now - self._last_update_time < self._update_interval_seconds:
            return

        trade = self.open_trade
        if trade is None:
            return

        current_price = self.broker.get_latest_price(instrument) or self.feed.get_latest_price(instrument)
        if current_price is None and latest_bar is not None:
            current_price = float(latest_bar["Close"])
        if current_price is None:
            logger.info("[%s] %s — position open, awaiting price data", datetime.now(ET).strftime("%H:%M ET"), instrument)
            return

        direction = "LONG" if trade.direction == SignalDirection.LONG else "SHORT"
        if trade.direction == SignalDirection.LONG:
            pnl = (current_price - trade.entry_price) * point_value * trade.contracts
        else:
            pnl = (trade.entry_price - current_price) * point_value * trade.contracts

        duration_min = 0
        if trade.entry_time:
            try:
                duration_min = (pd.Timestamp.now(tz=ET) - pd.Timestamp(trade.entry_time)).total_seconds() / 60
            except Exception:
                pass

        # Console P&L update
        sl_dist = abs(current_price - trade.stop_loss)
        tp_dist = abs(trade.take_profit - current_price)
        time_et = datetime.now(ET).strftime("%H:%M ET")
        logger.info(
            "[%s] %s @ %s | P&L: $%+.2f | SL: -%.2f pts away | TP: +%.2f pts away | %d min",
            time_et, instrument, f"{current_price:,.2f}", pnl, sl_dist, tp_dist, int(duration_min),
        )

        self.desktop.send_position_update(instrument, direction, trade.entry_price, current_price, pnl, duration_min)
        self._last_update_time = now

    def _append_trade_journal(self, trade: Trade, instrument: str, status_str: str, duration_min: float):
        """Append a formatted trade summary to output/trade_journal.md."""
        journal_path = Path("output/trade_journal.md")
        journal_path.parent.mkdir(parents=True, exist_ok=True)

        trade_num = len(self.closed_trades)
        direction = "LONG" if trade.direction == SignalDirection.LONG else "SHORT"
        date_str = str(trade.entry_time)[:10] if trade.entry_time else "?"
        entry_time_str = str(trade.entry_time)[:16] if trade.entry_time else "?"
        exit_time_str = str(trade.exit_time)[:16] if trade.exit_time else "?"

        # Get trend for journal
        trend_str = "N/A"
        if self.require_htf_bias:
            try:
                trend = self.trend_detector.get_trend(instrument)
                trend_str = trend.value.capitalize()
            except Exception:
                pass

        fvg_zone = "N/A"
        if hasattr(trade, 'fvg_top') and hasattr(trade, 'fvg_bottom') and trade.fvg_top and trade.fvg_bottom:
            fvg_zone = f"{trade.fvg_bottom:,.2f} - {trade.fvg_top:,.2f}"

        sl_hit = "hit" if status_str == "SL Hit" else "not hit"
        tp_hit = "hit" if status_str == "TP Hit" else "not hit"

        entry = (
            f"\n## Trade #{trade_num} — {direction} {instrument} | {date_str}\n\n"
            f"| Field | Value |\n"
            f"|-------|-------|\n"
            f"| Entry | {trade.entry_price:,.2f} @ {entry_time_str} |\n"
            f"| Exit  | {trade.exit_price:,.2f} @ {exit_time_str} |\n"
            f"| Duration | {int(duration_min)} min |\n"
            f"| SL | {trade.stop_loss:,.2f} ({sl_hit}) |\n"
            f"| TP | {trade.take_profit:,.2f} ({tp_hit}) |\n"
            f"| Status | {status_str} |\n"
            f"| P&L | ${trade.pnl:+,.2f} |\n"
            f"| Commission | -${trade.commission:.2f} |\n"
            f"| Net P&L | ${trade.net_pnl:+,.2f} |\n"
            f"| FVG Zone | {fvg_zone} |\n"
            f"| 4H Trend | {trend_str} |\n\n"
        )

        with open(journal_path, "a") as f:
            if journal_path.stat().st_size == 0:
                f.write("# Trade Journal\n")
            f.write(entry)

        logger.info("Trade journal updated: %s", journal_path)

    def run_test(self, instrument: str = "MNQ", contracts: int = 5, duration_seconds: int = 300, poll_seconds: int = 10):
        """Run a test trade — immediately open a long, show live P&L, auto-close after duration.

        Bypasses all strategy/signal logic. Proof-of-life for the trading engine.
        Uses the configured broker (SimulatedBroker or TradovateBroker).
        """
        spec = self.instruments.get(instrument, {})
        point_value = spec.get("point_value", 2.0)

        logger.info("=== PAPER TRADE TEST MODE ===")
        logger.info("Broker: %s", type(self.broker).__name__)
        logger.info("Fetching current %s price...", instrument)

        data = self.feed.get_latest_candles(instrument, "5m", count=1)
        if data.empty:
            logger.error("Could not fetch price data. Check internet connection.")
            return

        entry_price = float(data.iloc[-1]["Close"])
        entry_time = pd.Timestamp.now(tz=ET)
        commission = 3.50 * contracts * 2  # round-trip

        # Wide SL/TP so they never trigger during a 5-min test
        stop_loss = entry_price - 500.0
        take_profit = entry_price + 500.0

        # Create a synthetic signal for the broker
        test_signal = TradeSignal(
            direction=SignalDirection.LONG,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            sl_distance=500.0,
            tp_distance=500.0,
            fvg_top=0.0,
            fvg_bottom=0.0,
            fvg_midpoint=0.0,
            timestamp=entry_time,
            instrument=instrument,
        )

        result = self.broker.open_position(test_signal, contracts, commission)
        if not result.success:
            logger.error("Failed to open test position: %s", result.error)
            return

        fill_price = result.fill_price
        trade = Trade(
            entry_time=entry_time,
            exit_time=None,
            direction=SignalDirection.LONG,
            instrument=instrument,
            entry_price=fill_price,
            exit_price=None,
            stop_loss=stop_loss,
            take_profit=take_profit,
            contracts=contracts,
            status=TradeStatus.OPEN,
            commission=commission,
        )

        logger.info(
            "OPENED: Long %s @ %s | %d contracts | Will close in %d:%02d",
            instrument, f"{fill_price:,.2f}", contracts,
            duration_seconds // 60, duration_seconds % 60,
        )

        elapsed = 0
        try:
            while elapsed < duration_seconds:
                time.sleep(poll_seconds)
                elapsed += poll_seconds

                current_price = self.broker.get_latest_price(instrument) or self.feed.get_latest_price(instrument)
                if current_price is None:
                    logger.warning("[%d:%02d] Could not fetch price", elapsed // 60, elapsed % 60)
                    continue
                unrealized_pnl = (current_price - fill_price) * point_value * contracts

                # Check if broker's bracket fired (relevant for TradovateBroker)
                status = self.broker.sync_position()
                if not status.is_open:
                    logger.info("Bracket order filled during test — position closed by exchange")
                    break

                mins, secs = divmod(elapsed, 60)
                logger.info(
                    "[%d:%02d] %s @ %s | Unrealized P&L: $%+.2f",
                    mins, secs, instrument, f"{current_price:,.2f}", unrealized_pnl,
                )
        except KeyboardInterrupt:
            logger.info("Test interrupted — closing position early")

        # Close position via broker
        status = self.broker.sync_position()
        if status.is_open:
            latest_price = (
                self.broker.get_latest_price(instrument)
                or self.feed.get_latest_price(instrument)
                or fill_price
            )
            close_result = self.broker.close_position(exit_price=latest_price)
            exit_price = close_result.fill_price if close_result.success else latest_price
        else:
            # Position already closed by bracket
            exit_price = (
                self.broker.get_latest_price(instrument)
                or self.feed.get_latest_price(instrument)
                or fill_price
            )

        exit_time = pd.Timestamp.now(tz=ET)
        pnl = (exit_price - fill_price) * point_value * contracts
        net_pnl = pnl - commission
        actual_elapsed = elapsed

        trade.exit_price = exit_price
        trade.exit_time = exit_time
        trade.status = TradeStatus.CLOSED_FLATTEN
        trade.pnl = pnl
        trade.net_pnl = net_pnl

        # Persist
        self._save_trade(trade)

        # Summary
        mins, secs = divmod(actual_elapsed, 60)
        logger.info("[%d:%02d] Time's up — closing position", mins, secs)
        logger.info("CLOSED: Long %s @ %s | %d contracts", instrument, f"{exit_price:,.2f}", contracts)
        logger.info("========================================")
        logger.info("  TEST TRADE RESULT")
        logger.info("  Entry:      %s", f"{fill_price:,.2f}")
        logger.info("  Exit:       %s", f"{exit_price:,.2f}")
        logger.info("  P&L:        $%+.2f", pnl)
        logger.info("  Commission: -$%.2f", commission)
        logger.info("  Net P&L:    $%+.2f", net_pnl)
        logger.info("  Duration:   %d:%02d", mins, secs)
        logger.info("========================================")
        logger.info("Trade saved to %s", self.db_path)

    def _print_session_summary(self):
        """Print session summary on exit."""
        total = len(self.closed_trades)
        if total == 0:
            logger.info("No trades this session.")
            return

        wins = sum(1 for t in self.closed_trades if t.net_pnl > 0)
        net = sum(t.net_pnl for t in self.closed_trades)
        logger.info(f"\nSession Summary: {total} trades | {wins} wins | Net P&L: ${net:+.2f}")
        logger.info(f"Final Balance: ${self.account.current_balance:,.2f}")
