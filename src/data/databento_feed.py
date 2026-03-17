"""Databento data feed for high-resolution futures data.

Downloads 1-second (or any resolution) OHLCV bars from Databento's
historical API and caches them locally as CSV to avoid re-downloading.

Requires a Databento API key in config/credentials.yaml.
"""

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

try:
    import databento as db
except ImportError:
    db = None

from src.data.feed import DataFeed

logger = logging.getLogger(__name__)

# Map our instrument names to Databento continuous contract symbols
# Format: [ROOT].[ROLL_RULE].[RANK] with stype_in="continuous"
# .c = calendar (expiration-based roll), .0 = front month
SYMBOL_MAP = {
    "MNQ": "MNQ.c.0",
    "MES": "MES.c.0",
    "NQ": "NQ.c.0",
    "ES": "ES.c.0",
}

# Map interval strings to Databento schema names
SCHEMA_MAP = {
    "1s": "ohlcv-1s",
    "1m": "ohlcv-1m",
    "5m": "ohlcv-1s",   # No native 5m — download 1s, aggregate locally
    "1h": "ohlcv-1h",
    "1d": "ohlcv-1d",
}

DATASET = "GLBX.MDP3"  # CME Globex


class DatabentoFeed(DataFeed):
    """Databento historical data feed with local CSV caching.

    Downloads data once, caches as CSV. Subsequent calls for the same
    symbol/interval/date range load from cache (free, instant).
    """

    def __init__(self, api_key: str, cache_dir: str = "output/cache/databento"):
        if db is None:
            raise ImportError("databento package not installed. Run: pip install databento")
        if not api_key:
            raise ValueError("Databento API key is required. Set it in config/credentials.yaml")

        self.client = db.Historical(api_key)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, symbol: str, schema: str, start: str, end: str) -> Path:
        """Generate a deterministic cache filename."""
        safe_start = start.replace("-", "")
        safe_end = end.replace("-", "")
        return self.cache_dir / f"{symbol}_{schema}_{safe_start}_{safe_end}.csv"

    def _resolve_symbol(self, symbol: str) -> str:
        return SYMBOL_MAP.get(symbol.upper(), symbol)

    def _download_or_cache(
        self,
        symbol: str,
        schema: str,
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """Download from Databento or load from local cache."""
        db_symbol = self._resolve_symbol(symbol)
        cache_file = self._cache_path(symbol.upper(), schema, start, end)

        if cache_file.exists():
            logger.info(f"Loading cached data: {cache_file.name}")
            data = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            return data

        logger.info(f"Downloading {db_symbol} {schema} from {start} to {end}...")

        # Check cost first
        cost = self.client.metadata.get_cost(
            dataset=DATASET,
            symbols=[db_symbol],
            stype_in="continuous",
            schema=schema,
            start=start,
            end=end,
        )
        logger.info(f"Download cost: ${cost:.2f} (deducted from your credits)")

        # Download
        result = self.client.timeseries.get_range(
            dataset=DATASET,
            symbols=[db_symbol],
            stype_in="continuous",
            schema=schema,
            start=start,
            end=end,
        )

        df = result.to_df()

        if df.empty:
            logger.warning("No data returned from Databento")
            return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

        # Normalize columns to match existing codebase convention
        df = self._normalize(df)

        # Cache locally
        df.to_csv(cache_file)
        logger.info(f"Cached {len(df)} bars → {cache_file.name}")

        return df

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize Databento DataFrame to match codebase OHLCV format.

        Databento returns lowercase columns (open, high, low, close, volume)
        with a ts_event timestamp. We convert to Title case with DatetimeIndex.
        """
        # Databento DataFrames have ts_event as the timestamp
        if "ts_event" in df.columns:
            df = df.set_index("ts_event")
        elif "ts_event" in df.index.names:
            pass  # already indexed
        # to_df() may already set the index

        # Ensure timezone-naive DatetimeIndex
        if df.index.tz is not None:
            df.index = df.index.tz_convert("US/Eastern").tz_localize(None)

        # Rename to Title case
        col_map = {}
        for col in df.columns:
            lower = col.lower()
            if lower == "open":
                col_map[col] = "Open"
            elif lower == "high":
                col_map[col] = "High"
            elif lower == "low":
                col_map[col] = "Low"
            elif lower == "close":
                col_map[col] = "Close"
            elif lower == "volume":
                col_map[col] = "Volume"

        df = df.rename(columns=col_map)

        # Keep only OHLCV
        ohlcv_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[ohlcv_cols].copy()

        # Drop rows where all OHLCV are zero (no trades in that second)
        df = df[(df["Open"] != 0) | (df["Volume"] != 0)]

        return df

    def get_candles(
        self,
        symbol: str,
        interval: str = "1s",
        start: datetime | None = None,
        end: datetime | None = None,
        limit: int | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV candles from Databento.

        Args:
            symbol: Instrument name (MNQ, MES, NQ, ES).
            interval: Bar size — "1s", "1m", "1h", "1d".
            start: Start date (required for Databento).
            end: End date (defaults to today).
            limit: Max rows to return (tail).
        """
        schema = SCHEMA_MAP.get(interval, "ohlcv-1s")

        if start is None:
            # Default: last 30 days
            start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            from datetime import timedelta
            start = start - timedelta(days=30)

        if end is None:
            end = datetime.now()

        start_str = start.strftime("%Y-%m-%d")
        end_str = end.strftime("%Y-%m-%d")

        data = self._download_or_cache(symbol, schema, start_str, end_str)

        if limit and len(data) > limit:
            data = data.tail(limit)

        return data

    def get_latest_candles(self, symbol: str, interval: str = "1s", count: int = 100) -> pd.DataFrame:
        """Fetch most recent N candles. For historical use only."""
        data = self.get_candles(symbol, interval)
        if len(data) > count:
            data = data.tail(count)
        return data

    def get_latest_price(self, symbol: str) -> float | None:
        """Not supported for historical-only feed. Returns None."""
        return None
