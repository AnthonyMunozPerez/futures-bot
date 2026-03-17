"""Simulated broker for paper trading.

Instant fills with configurable slippage. SL/TP checked against
bar data passed to sync_position(). No network calls.
"""

import logging
import uuid

import pandas as pd

from src.backtest.engine import TradeStatus
from src.broker.base import Broker, OrderResult, PositionStatus
from src.strategy.signals import SignalDirection, TradeSignal

logger = logging.getLogger(__name__)


class SimulatedBroker(Broker):
    """Paper trading broker — instant fills, local SL/TP checking."""

    def __init__(self, slippage_points: float = 0.25):
        self.slippage_points = slippage_points
        self._position: dict | None = None
        self._last_bar: pd.Series | None = None

    def open_position(
        self,
        signal: TradeSignal,
        contracts: int,
        commission: float,
    ) -> OrderResult:
        if self._position is not None:
            return OrderResult(success=False, error="Position already open")

        # Apply entry slippage (adverse direction)
        if signal.direction == SignalDirection.LONG:
            fill_price = signal.entry_price + self.slippage_points
        else:
            fill_price = signal.entry_price - self.slippage_points

        self._position = {
            "direction": signal.direction,
            "entry_price": fill_price,
            "stop_loss": signal.stop_loss,
            "take_profit": signal.take_profit,
            "contracts": contracts,
        }

        order_id = f"sim-{uuid.uuid4().hex[:8]}"
        logger.debug(f"SimulatedBroker: opened {signal.direction.value} @ {fill_price:.2f}")
        return OrderResult(success=True, order_id=order_id, fill_price=fill_price)

    def close_position(self, exit_price: float | None = None) -> OrderResult:
        if self._position is None:
            return OrderResult(success=False, error="No open position")

        if exit_price is None:
            if self._last_bar is not None:
                exit_price = float(self._last_bar["Close"])
            else:
                return OrderResult(success=False, error="No price available for close")

        # Apply exit slippage (adverse direction)
        pos = self._position
        if pos["direction"] == SignalDirection.LONG:
            fill_price = exit_price - self.slippage_points
        else:
            fill_price = exit_price + self.slippage_points

        self._position = None
        logger.debug(f"SimulatedBroker: closed @ {fill_price:.2f}")
        return OrderResult(success=True, order_id="sim-close", fill_price=fill_price)

    def sync_position(self, latest_bar: pd.Series | None = None) -> PositionStatus:
        if self._position is None:
            return PositionStatus(is_open=False)

        if latest_bar is None:
            return PositionStatus(is_open=True, net_qty=self._position["contracts"])

        self._last_bar = latest_bar
        pos = self._position

        # Check SL first (conservative — assume worst case)
        if pos["direction"] == SignalDirection.LONG:
            if latest_bar["Low"] <= pos["stop_loss"]:
                fill = pos["stop_loss"] - self.slippage_points
                self._position = None
                return PositionStatus(
                    is_open=False, exit_price=fill, exit_reason=TradeStatus.CLOSED_SL,
                )
            if latest_bar["High"] >= pos["take_profit"]:
                fill = pos["take_profit"] - self.slippage_points
                self._position = None
                return PositionStatus(
                    is_open=False, exit_price=fill, exit_reason=TradeStatus.CLOSED_TP,
                )
        else:
            if latest_bar["High"] >= pos["stop_loss"]:
                fill = pos["stop_loss"] + self.slippage_points
                self._position = None
                return PositionStatus(
                    is_open=False, exit_price=fill, exit_reason=TradeStatus.CLOSED_SL,
                )
            if latest_bar["Low"] <= pos["take_profit"]:
                fill = pos["take_profit"] + self.slippage_points
                self._position = None
                return PositionStatus(
                    is_open=False, exit_price=fill, exit_reason=TradeStatus.CLOSED_TP,
                )

        return PositionStatus(is_open=True, net_qty=pos["contracts"])

    def cancel_all_orders(self) -> bool:
        return True
