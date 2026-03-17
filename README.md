# Futures Trading Bot

Algorithmic futures trading system implementing an ICT-based order flow strategy on CME Micro E-mini contracts (MNQ, MES).

## Overview

This system implements a Draw on Liquidity (DOL) -> Market Structure Shift (MSS) -> Inverse Fair Value Gap (IFVG) strategy pipeline for intraday futures trading. It identifies institutional order flow patterns by detecting liquidity sweeps at key session levels, confirming directional bias through market structure shifts, and entering on fair value gap retests with defined risk parameters.

The bot supports two operational modes:
- **Backtesting** with Databento 1-second historical data for high-fidelity simulation
- **Paper trading** via Interactive Brokers TWS/Gateway for forward testing

All trade execution uses sub-bar resolution (1-second candles within 5-minute detection bars) to eliminate look-ahead bias and accurately model limit order fills.

## Architecture

```
src/
├── strategy/        Signal generation pipeline
│   ├── models.py           Shared data models (Bias, SwingPoint, DOLLevel, etc.)
│   ├── session_levels.py   Asia/London session high/low computation
│   ├── swing_detector.py   Swing point detection and structure classification
│   ├── dol_manager.py      DOL level management, sweep detection, bias determination
│   ├── mss_detector.py     Market structure shift detection
│   ├── fvg_detector.py     Fair value gap detection, body ratio filter, IFVG check
│   ├── filters.py          Session and time filters
│   ├── signals.py          Trade signal generation
│   └── trend_detector.py   Higher timeframe trend via EMA
│
├── backtest/        Backtesting engine
│   ├── engine.py           Bar-by-bar simulation with sub-bar execution
│   └── metrics.py          Performance metrics, equity curves, trade logs
│
├── data/            Market data feeds
│   ├── feed.py             Abstract base class
│   ├── databento_feed.py   Databento historical data (1s resolution)
│   └── ib_feed.py          Interactive Brokers real-time feed
│
├── broker/          Order execution
│   ├── base.py             Abstract broker interface
│   ├── simulated.py        Simulated fills for backtesting
│   ├── ib_broker.py        Interactive Brokers order routing
│   ├── ib_connection.py    IB TWS/Gateway connection management
│   └── ib_contract.py      IB contract specifications
│
├── risk/            Risk management
│   ├── position_sizer.py   Position sizing (fixed or risk-based)
│   └── prop_firm_rules.py  Prop firm drawdown and contract limits
│
├── paper/           Paper trading
│   └── paper_trader.py     Live paper trading loop
│
├── charting/        Visualization
│   ├── visualizer.py       Trade chart and equity curve plots
│   └── live_chart.py       Real-time chart updates
│
├── alerts/          Notifications
│   └── desktop.py          macOS desktop notifications
│
└── bot.py           CLI entry point
```

## Strategy Pipeline

The strategy executes a five-stage pipeline on each trading day:

```
Session Levels ──> DOL Sweep ──> MSS Confirm ──> IFVG Entry ──> TP/SL Exit
     |                |              |               |              |
 Asia/London     Price takes     Structure      FVG forms,     DOL target
 highs/lows      out a level     breaks in      price breaks   or fixed R:R
 + swing DOL     (liquidity)     new direction  back through
```

### 1. Draw on Liquidity (DOL)

Pre-market session levels (Asia high/low, London high/low) and detected swing points form the DOL map. These are the levels where resting liquidity is expected.

### 2. Sweep Detection

During the NY session, the engine monitors for price sweeping through DOL levels. A sweep is confirmed when price trades through a level then closes back on the opposite side (rejection), indicating institutional order flow absorbed the resting liquidity.

### 3. Market Structure Shift (MSS)

After a confirmed sweep, the engine watches for a break of the most recent swing point in the new bias direction. This confirms the directional shift. An auto-MSS option creates a synthetic MSS on sweep confirmation for faster entries.

### 4. IFVG Entry

With bias established and MSS confirmed, the engine scans for Fair Value Gaps on 5-minute bars. FVGs must pass strict filters (40-point minimum candle range, 90% body ratio). When price breaks back through an FVG (creating an Inverse FVG), a limit order is placed at the zone edge. Sub-bar detection runs on 1-second candles for precise timing.

A secondary FVG Retest entry mechanism provides additional opportunities on bias-aligned FVG retests with bounce confirmation.

### 5. Exit Management

- **Stop Loss**: Fixed distance (default 30 points for NQ/MNQ)
- **Take Profit**: Nearest DOL level meeting minimum R:R ratio (default 2:1), with fallback to fixed R:R (default 3:1)
- **EOD Flatten**: Open positions closed 5 minutes before session end

## Getting Started

### Prerequisites

- Python 3.12+
- [Databento](https://databento.com/) account (for historical data)
- Interactive Brokers TWS or Gateway (for paper trading)

### Installation

```bash
git clone <repo-url>
cd futures-bot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration

```bash
cp config/credentials.example.yaml config/credentials.yaml
```

Edit `config/credentials.yaml` with your API keys:

```yaml
databento:
  api_key: "your-databento-api-key"

ib:
  host: "127.0.0.1"
  port: 7497        # 7497 for paper, 7496 for live
  client_id: 1
```

Strategy parameters are in `config/strategy.yaml` and risk settings in `config/risk.yaml`.

## Usage

### Backtesting

Run a backtest on Databento 1-second data:

```bash
python -m src.bot backtest --instrument MNQ --start 2024-06-01 --end 2025-02-28
```

This downloads 1-second bars from Databento (cached locally after first download), aggregates to 5-minute bars for signal detection, and runs the full pipeline with sub-bar execution. Outputs:
- Trade log CSV
- Equity curve plot
- Trade chart with entries/exits marked

### Paper Trading

Connect to IB TWS/Gateway and run paper trading:

```bash
python -m src.bot paper --instrument MNQ --broker ib
```

### Convenience Scripts

```bash
python run_backtest_databento.py       # Run backtest with default settings
python run_download_databento.py       # Pre-download and cache Databento data
python run_ib_live_test.py             # Test IB connection with a quick trade
```

## Configuration

### Strategy (`config/strategy.yaml`)

| Section | Key Parameters |
|---------|---------------|
| `fvg` | `min_candle_range` (40pt NQ), `min_body_ratio` (0.90) |
| `entry` | `allow_ifvg`, `ifvg_entry_mode`, `allow_fvg_retest`, `market_fallback_after_bars` |
| `exit` | `sl_fixed_points` (30pt NQ), `min_rr_ratio` (2.0), `fallback_rr_ratio` (3.0) |
| `session` | `trading_session` (09:30-16:00 ET), `flatten_before_close_minutes` (5) |
| `dol` | `sweep_timeout_bars` (20), `include_swing_dol` |
| `mss` | `auto_mss_on_sweep_confirm`, `stale_mss_bars`, `max_mss_resets` |

### Risk (`config/risk.yaml`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `max_risk_per_trade` | $500 | Maximum dollar risk per trade |
| `fixed_contracts` | 10 | Number of contracts per trade |
| `trailing_max_drawdown` | $2,500 | Prop firm trailing drawdown limit |
| `daily_loss_limit` | $1,250 | Daily loss limit |
| `commission_per_contract` | $0.35 | Round-trip commission |

## Testing

```bash
pytest                          # Run all tests
pytest tests/test_backtest.py   # Run specific test file
pytest -v                       # Verbose output
```

Test coverage includes:
- FVG detection and filtering
- IFVG break-through detection
- Swing point detection and structure classification
- Session level computation
- DOL sweep detection and confirmation
- MSS detection
- Position sizing and prop firm rules
- End-to-end backtest scenarios

## Tech Stack

- **Python 3.12** with type hints
- **pandas** / **numpy** for time series data and vectorized operations
- **Databento SDK** for CME historical market data (1-second resolution)
- **IB API** (`ibapi`) for live market data and order execution
- **matplotlib** / **mplfinance** for charting
- **PyYAML** for configuration
- **pytest** for testing
