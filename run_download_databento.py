"""One-click bulk Databento data download. Press Play in PyCharm.

Downloads as many months of MNQ 1-second data as possible within
a $100 budget. Works backwards from most recent data (most useful
for strategy testing) to oldest.

Safety features:
- Checks cost BEFORE every monthly download
- Tracks cumulative spend, stops at budget cap
- Skips months already cached locally (free)
- Will NEVER exceed your budget — aborts before overspending
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime
from dateutil.relativedelta import relativedelta

from src.bot import load_config, setup_logging
from src.data.databento_feed import DatabentoFeed, DATASET, SYMBOL_MAP

setup_logging()

# ── Config ───────────────────────────────────────────────────
BUDGET_CAP = 100.00       # Max dollars to spend this run
INSTRUMENT = "MNQ"
SCHEMA = "ohlcv-1s"

# MNQ launched May 2019 — go back as far as data exists
EARLIEST = datetime(2019, 6, 1)
LATEST = datetime(2026, 3, 1)   # Up to recent complete month

# ── Load credentials ─────────────────────────────────────────
strategy, risk, credentials = load_config()

api_key = credentials.get("databento", {}).get("api_key", "")
if not api_key:
    print("\nDatabento API key not found!")
    print("   Open config/credentials.yaml and paste your key under databento.api_key")
    sys.exit(1)

feed = DatabentoFeed(api_key)

# ── Build monthly chunks (newest first) ─────────────────────
chunks = []
cursor = LATEST
while cursor > EARLIEST:
    chunk_start = cursor - relativedelta(months=1)
    if chunk_start < EARLIEST:
        chunk_start = EARLIEST
    chunks.append((chunk_start, cursor))
    cursor = chunk_start

print("\n--- Databento Bulk Download — MNQ 1s Data ---\n")
print(f"  Budget cap:     ${BUDGET_CAP:.2f}")
print(f"  Months to try:  {len(chunks)} (newest → oldest)")
print(f"  Range:          {EARLIEST.strftime('%Y-%m')} → {LATEST.strftime('%Y-%m')}")
print()

# ── Download loop ────────────────────────────────────────────
total_spent = 0.0
months_downloaded = 0
months_cached = 0
db_symbol = SYMBOL_MAP[INSTRUMENT]

for i, (start, end) in enumerate(chunks):
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")
    label = start.strftime("%b %Y")

    # Check if already cached
    cache_file = feed._cache_path(INSTRUMENT, SCHEMA, start_str, end_str)
    if cache_file.exists():
        print(f"  [{i+1:2d}/{len(chunks)}] {label:>8}  cached (free)")
        months_cached += 1
        continue

    # Check cost BEFORE downloading
    try:
        cost = feed.client.metadata.get_cost(
            dataset=DATASET,
            symbols=[db_symbol],
            stype_in="continuous",
            schema=SCHEMA,
            start=start_str,
            end=end_str,
        )
    except Exception as e:
        print(f"  [{i+1:2d}/{len(chunks)}] {label:>8}  cost check failed: {e}")
        continue

    # Would this push us over budget?
    if total_spent + cost > BUDGET_CAP:
        print(f"  [{i+1:2d}/{len(chunks)}] {label:>8}  ${cost:.2f} would exceed budget (${total_spent:.2f} + ${cost:.2f} = ${total_spent + cost:.2f})")
        print(f"\n  Stopping — budget cap of ${BUDGET_CAP:.2f} reached.")
        break

    # Download
    print(f"  [{i+1:2d}/{len(chunks)}] {label:>8}  downloading... (${cost:.2f})", end="", flush=True)
    try:
        data = feed.get_candles(INSTRUMENT, interval="1s", start=start, end=end)
        total_spent += cost
        months_downloaded += 1
        print(f"  {len(data):,} bars")
    except Exception as e:
        print(f"  failed: {e}")
        continue

# ── Summary ──────────────────────────────────────────────────
print("\n" + "-" * 50)
print(f"  Downloaded:  {months_downloaded} new months")
print(f"  Cached:      {months_cached} months (already had)")
print(f"  Total spent: ${total_spent:.2f} / ${BUDGET_CAP:.2f} budget")
print(f"  Remaining:   ${BUDGET_CAP - total_spent:.2f} of budget")
print("-" * 50)
print("\nAll data saved to output/cache/databento/")
print("  Run run_backtest_databento.py to backtest on this data.")
print()
