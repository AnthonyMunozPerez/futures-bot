"""Broker abstraction layer.

Provides a unified interface for order execution. Implementations
handle the details of simulated fills vs. real API calls.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import pandas as pd

from src.backtest.engine import TradeStatus
from src.strategy.signals import TradeSignal


@dataclass
class OrderResult:
    """Result of an order placement or close."""
    success: bool
    order_id: str | None = None
    fill_price: float | None = None
    error: str | None = None


@dataclass
class PositionStatus:
    """Current state of a broker position."""
    is_open: bool
    net_qty: int = 0
    exit_price: float | None = None
    exit_reason: TradeStatus | None = None


class Broker(ABC):
    """Abstract base class for broker implementations."""

    @abstractmethod
    def open_position(
        self,
        signal: TradeSignal,
        contracts: int,
        commission: float,
    ) -> OrderResult:
        """Place an entry order with bracket (SL + TP).

        Args:
            signal: Trade signal with entry, SL, TP levels.
            contracts: Number of contracts to trade.
            commission: Round-trip commission cost.

        Returns:
            OrderResult with fill price if successful.
        """
        pass

    @abstractmethod
    def close_position(self, exit_price: float | None = None) -> OrderResult:
        """Close/flatten the current position.

        Args:
            exit_price: Price to close at (used by SimulatedBroker,
                        ignored by live brokers that get fill from exchange).

        Returns:
            OrderResult with fill price.
        """
        pass

    @abstractmethod
    def sync_position(self, latest_bar: pd.Series | None = None) -> PositionStatus:
        """Check current position state.

        SimulatedBroker uses latest_bar to check SL/TP hits.
        Live brokers poll the exchange and ignore latest_bar.

        Returns:
            PositionStatus indicating if position is open/closed and exit details.
        """
        pass

    @abstractmethod
    def cancel_all_orders(self) -> bool:
        """Cancel all open orders. Returns True on success."""
        pass

    def get_latest_price(self, instrument: str) -> float | None:
        """Get the latest price for an instrument from the broker.

        Default returns None. Override in brokers with streaming data.
        """
        return None
