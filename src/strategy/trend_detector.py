"""4H trend detection using EMA on resampled candles.

Fetches 1H candles from the provided data feed, resamples to 4H, and uses
EMA(20) to determine trend direction for filtering FVG entries.
"""

import logging
import time
from enum import Enum

import pandas as pd

from src.data.feed import DataFeed

logger = logging.getLogger(__name__)


class TrendDirection(Enum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class TrendDetector:
    """Detects 4H trend direction using EMA on resampled candles."""

    def __init__(self, feed: DataFeed | None = None, ema_period: int = 20, cache_seconds: int = 300):
        self.ema_period = ema_period
        self.feed = feed
        self._cache_seconds = cache_seconds
        self._cache: dict[str, tuple[TrendDirection, float]] = {}

    def get_trend(self, instrument: str) -> TrendDirection:
        """Get the current 4H trend direction for an instrument.

        Returns cached result if less than cache_seconds old.
        """
        if self.feed is None:
            logger.warning("No data feed configured for TrendDetector — returning NEUTRAL")
            return TrendDirection.NEUTRAL

        now = time.time()
        if instrument in self._cache:
            cached_trend, cached_time = self._cache[instrument]
            if now - cached_time < self._cache_seconds:
                return cached_trend

        trend = self._compute_trend(instrument)
        self._cache[instrument] = (trend, now)
        return trend

    def _compute_trend(self, instrument: str) -> TrendDirection:
        """Fetch 1H data, resample to 4H, compute EMA, determine trend."""
        try:
            data_1h = self.feed.get_latest_candles(instrument, interval="1h", count=200)
        except Exception as e:
            logger.warning("Failed to fetch 1H data for trend: %s", e)
            return TrendDirection.NEUTRAL

        if data_1h.empty or len(data_1h) < self.ema_period * 4:
            logger.warning("Insufficient 1H data for 4H EMA(%d)", self.ema_period)
            return TrendDirection.NEUTRAL

        # Resample 1H to 4H
        data_4h = data_1h.resample("4h").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna()

        if len(data_4h) < self.ema_period:
            logger.warning("Only %d 4H bars after resample (need %d)", len(data_4h), self.ema_period)
            return TrendDirection.NEUTRAL

        # Calculate EMA on 4H closes
        data_4h["EMA"] = data_4h["Close"].ewm(span=self.ema_period, adjust=False).mean()

        last_close = float(data_4h["Close"].iloc[-1])
        last_ema = float(data_4h["EMA"].iloc[-1])

        # Require >0.1% separation from EMA to avoid chop
        threshold = last_ema * 0.001
        diff = last_close - last_ema

        if diff > threshold:
            return TrendDirection.BULLISH
        elif diff < -threshold:
            return TrendDirection.BEARISH
        else:
            return TrendDirection.NEUTRAL
