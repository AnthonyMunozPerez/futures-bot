"""IB historical data feed — real-time candles from the same IBKR connection used for trading.

Provides live data for paper trading and live trading via TWS/Gateway.
Backtests use DatabentoFeed for 1-second resolution data.
"""

import logging
import math
from datetime import datetime

import pandas as pd

from src.broker.ib_connection import IBApp
from src.broker.ib_contract import make_mnq_contract, make_mes_contract, make_nq_contract, make_es_contract
from src.data.feed import DataFeed

logger = logging.getLogger(__name__)

# Interval string -> IB bar size
INTERVAL_MAP = {
    "1m": "1 min", "2m": "2 mins", "5m": "5 mins",
    "15m": "15 mins", "30m": "30 mins", "1h": "1 hour", "1d": "1 day",
}

# Approximate minutes per bar for duration calculation
_INTERVAL_MINUTES = {
    "1m": 1, "2m": 2, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "1d": 1440,
}


def _calculate_duration(interval: str, count: int) -> str:
    """Compute an IB duration string that covers *count* bars of *interval*.

    IB requires durations like "1 D", "2 D", "1 W", etc.
    We add a 50 % buffer then round up, and trim with .tail(count) later.
    """
    minutes_per_bar = _INTERVAL_MINUTES.get(interval, 5)
    total_minutes = minutes_per_bar * count * 1.5  # 50 % buffer
    days = max(1, math.ceil(total_minutes / (23 * 60)))  # NQ trades ~23 h/day

    if days <= 5:
        return f"{days} D"
    weeks = math.ceil(days / 7)
    return f"{weeks} W"


def _make_contract(instrument: str):
    """Build an IB Contract for the given instrument."""
    name = instrument.upper()
    if name == "NQ":
        return make_nq_contract()
    if name == "ES":
        return make_es_contract()
    if name == "MES":
        return make_mes_contract()
    return make_mnq_contract()


class IBDataFeed(DataFeed):
    """Data feed backed by IB historical data requests.

    Uses the same IBApp connection that places orders, so candle
    timestamps are real-time.
    """

    def __init__(self, app: IBApp):
        self._app = app
        # Reuse IBBroker's market data subscriptions for latest price
        self._market_data_ticker_ids: dict[str, int] = {}

    def get_candles(
        self,
        symbol: str,
        interval: str = "5m",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        bar_size = INTERVAL_MAP.get(interval)
        if bar_size is None:
            raise ValueError(f"Unsupported interval '{interval}'. Use one of {list(INTERVAL_MAP)}")

        contract = _make_contract(symbol)
        end_dt = end.strftime("%Y%m%d-%H:%M:%S") if end else ""

        if start and end:
            delta_days = max(1, (end - start).days + 1)
            duration = f"{delta_days} D"
        elif limit:
            duration = _calculate_duration(interval, limit)
        else:
            duration = "2 D"

        bars = self._app.get_historical_bars(
            contract, end_datetime=end_dt, duration=duration,
            bar_size=bar_size, what_to_show="TRADES", use_rth=0,
        )

        if not bars:
            logger.warning("IB returned 0 bars for %s %s", symbol, interval)
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        df = pd.DataFrame(bars)
        df.index = pd.to_datetime(df["date"])
        df.index.name = None
        df = df.rename(columns={
            "open": "Open", "high": "High", "low": "Low",
            "close": "Close", "volume": "Volume",
        })
        df = df[["Open", "High", "Low", "Close", "Volume"]]

        if limit and len(df) > limit:
            df = df.tail(limit)

        return df

    def get_latest_candles(self, symbol: str, interval: str = "5m", count: int = 100) -> pd.DataFrame:
        return self.get_candles(symbol, interval, limit=count)

    def get_latest_price(self, symbol: str) -> float | None:
        if not self._app.is_connected():
            return None

        if symbol not in self._market_data_ticker_ids:
            contract = _make_contract(symbol)
            try:
                ticker_id = self._app.subscribe_market_data(contract)
                self._market_data_ticker_ids[symbol] = ticker_id
            except Exception as e:
                logger.warning("Failed to subscribe market data for %s: %s", symbol, e)
                return None

        ticker_id = self._market_data_ticker_ids[symbol]
        return self._app.get_tick_price(ticker_id)
