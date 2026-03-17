"""One-click Databento backtest. Press Play in PyCharm.

Loads ALL cached MNQ 1-second data from output/cache/databento/
and runs the FVG backtest. No downloads, no cost, instant.

Run run_download_databento.py first to download the data.
"""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(__file__))

from pathlib import Path

import pandas as pd

from src.bot import load_config, setup_logging
from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_metrics, print_report, print_pipeline_funnel, export_trade_log, plot_equity_curve
from src.charting.visualizer import plot_backtest_trades
from src.alerts.desktop import DesktopAlert

setup_logging()

# ── Config ───────────────────────────────────────────────────
INSTRUMENT = "MNQ"
CACHE_DIR = Path("output/cache/databento")

# ── Load config ──────────────────────────────────────────────
strategy, risk, credentials = load_config()

# Override prop firm limits so backtest shows raw strategy performance
risk["prop_firm"]["trailing_max_drawdown"] = float("inf")
risk["prop_firm"]["daily_loss_limit"] = float("inf")

# ── Load all cached data ─────────────────────────────────────
print("\n--- FVG Backtest — Databento 1s Data ---\n")

cache_files = sorted(CACHE_DIR.glob(f"{INSTRUMENT}_ohlcv-1s_*.csv"))

if not cache_files:
    print("No cached data found!")
    print("   Run run_download_databento.py first to download data.")
    sys.exit(1)

print(f"Found {len(cache_files)} cached data files:")
frames = []
for f in cache_files:
    df = pd.read_csv(f, index_col=0, parse_dates=True)
    print(f"  {f.name} — {len(df):,} bars")
    frames.append(df)

data_1s = pd.concat(frames)
data_1s = data_1s[~data_1s.index.duplicated(keep="last")]
data_1s = data_1s.sort_index()

print(f"\nTotal: {len(data_1s):,} 1-second bars")
print(f"  Range: {data_1s.index[0]} → {data_1s.index[-1]}")

# ── Aggregate to 5m for FVG detection ───────────
data_5m = data_1s.resample("5min").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Volume": "sum",
}).dropna()

print(f"Aggregated to {len(data_5m):,} 5-minute bars for FVG detection")
print(f"Using 1-second sub-bars for entry/exit resolution")
print()

# ── Progress bar ──────────────────────────────────────────────
_start_time = time.monotonic()

def _on_progress(current: int, total: int, timestamp):
    elapsed = time.monotonic() - _start_time
    pct = current / total if total else 1
    filled = int(30 * pct)
    bar = "=" * filled + "-" * (30 - filled)
    eta = ""
    if pct > 0.01 and pct < 1:
        remaining = elapsed / pct * (1 - pct)
        eta = f" | ETA {int(remaining)}s"
    ts_str = str(timestamp)[:10] if hasattr(timestamp, 'date') else str(timestamp)[:10]
    print(f"\r  [{bar}] {pct:5.1%} | Bar {current:,}/{total:,} | {ts_str}{eta}   ", end="", flush=True)
    if pct >= 1:
        print()

# ── Run backtest ─────────────────────────────────────────────
engine = BacktestEngine(strategy, risk)
result = engine.run(data_5m, instrument=INSTRUMENT, data_1m=data_1s, progress_callback=_on_progress)
duration = time.monotonic() - _start_time

# ── Results ──────────────────────────────────────────────────
metrics = compute_metrics(result)
print_report(metrics)
print_pipeline_funnel(result)

csv_path = export_trade_log(result)
print(f"\nTrade log saved: {csv_path}")

equity_path = plot_equity_curve(result)
print(f"Equity curve saved: {equity_path}")

chart_path = plot_backtest_trades(data_5m, result.trades, instrument=INSTRUMENT)
print(f"Trade chart saved: {chart_path}")

# ── Desktop notification ──────────────────────────────────────
net_pnl = result.ending_balance - result.starting_balance
return_pct = (net_pnl / result.starting_balance) * 100
DesktopAlert().send_backtest_complete(
    instrument=INSTRUMENT,
    trade_count=len(result.trades),
    net_pnl=net_pnl,
    return_pct=return_pct,
    duration_seconds=duration,
)

print("\nDone.")
