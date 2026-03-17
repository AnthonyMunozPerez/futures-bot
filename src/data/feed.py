"""Data feed abstraction layer.

Provides a unified interface for fetching OHLCV candle data.
Implementations: DatabentoFeed (backtest), IBDataFeed (live).
"""

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd


class DataFeed(ABC):
    """Abstract base class for data feeds."""

    @abstractmethod
    def get_candles(
        self,
        symbol: str,
        interval: str,
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV candles.

        Returns DataFrame with columns: Open, High, Low, Close, Volume
        Index is DatetimeIndex.
        """
        pass

    @abstractmethod
    def get_latest_candles(self, symbol: str, interval: str, count: int = 100) -> pd.DataFrame:
        """Fetch the most recent N candles (for live polling)."""
        pass

    @abstractmethod
    def get_latest_price(self, symbol: str) -> float | None:
        """Fetch the most recent traded price (lightweight, no full history download)."""
        pass
