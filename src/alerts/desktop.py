"""macOS native desktop notification sender.

Uses osascript to send notifications — no dependencies required.
"""

import logging
import subprocess

from src.strategy.signals import TradeSignal, SignalDirection

logger = logging.getLogger(__name__)


class DesktopAlert:
    """Send trade alerts via macOS desktop notifications."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def send_signal(self, signal: TradeSignal, contracts: int, total_risk: float, **kwargs):
        """Send a desktop notification for a trade signal."""
        if not self.enabled:
            return

        direction = "LONG" if signal.direction == SignalDirection.LONG else "SHORT"
        title = f"FVG Alert — {signal.instrument} {direction}"
        body = (
            f"Entry: {signal.entry_price:.2f} | "
            f"SL: {signal.stop_loss:.2f} | "
            f"TP: {signal.take_profit:.2f} | "
            f"{contracts} contracts (${total_risk:.2f} risk)"
        )

        self._notify(title, body)

    def send_daily_summary(self, summary: str):
        """Send daily summary as desktop notification."""
        if not self.enabled:
            return
        self._notify("FVG Bot — Daily Summary", summary[:200])

    def send_position_update(self, instrument: str, direction: str, entry_price: float,
                             current_price: float, pnl: float, duration_min: float):
        """Periodic P&L update while in a position."""
        if not self.enabled:
            return

        pnl_sign = "+" if pnl >= 0 else ""
        title = f"{instrument} {direction} — P&L Update"
        body = (
            f"Entry: {entry_price:,.2f} | Now: {current_price:,.2f} | "
            f"P&L: {pnl_sign}${pnl:.2f} | {int(duration_min)} min"
        )
        self._notify(title, body)

    def send_trade_exit(self, instrument: str, direction: str, entry_price: float,
                        exit_price: float, pnl: float, duration_min: float, status: str):
        """Summary notification when a trade closes."""
        if not self.enabled:
            return

        pnl_sign = "+" if pnl >= 0 else ""
        title = f"CLOSED — {instrument} {direction} ({status})"
        body = (
            f"Entry: {entry_price:,.2f} | Exit: {exit_price:,.2f} | "
            f"P&L: {pnl_sign}${pnl:.2f} | {int(duration_min)} min"
        )
        self._notify(title, body)

    def send_backtest_complete(
        self, instrument: str, trade_count: int, net_pnl: float,
        return_pct: float, duration_seconds: float,
    ):
        """Desktop notification when a backtest finishes."""
        if not self.enabled:
            return
        pnl_sign = "+" if net_pnl >= 0 else ""
        mins, secs = divmod(int(duration_seconds), 60)
        title = f"Backtest Complete — {instrument}"
        body = (
            f"{trade_count} trades | P&L: {pnl_sign}${net_pnl:,.2f} "
            f"({pnl_sign}{return_pct:.2f}%) | {mins}m {secs}s"
        )
        self._notify(title, body)

    def _notify(self, title: str, body: str):
        """Send a macOS notification via osascript."""
        # Escape quotes for AppleScript
        title = title.replace('"', '\\"')
        body = body.replace('"', '\\"')

        script = f'display notification "{body}" with title "{title}"'
        try:
            subprocess.run(
                ["osascript", "-e", script],
                capture_output=True, timeout=5,
            )
            logger.info(f"Desktop notification: {title}")
        except Exception as e:
            logger.error(f"Failed to send desktop notification: {e}")
