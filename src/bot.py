"""Main entry point for the FVG trading bot.

Usage:
    # Run backtest with Databento 1-second data
    python -m src.bot backtest --instrument MNQ --start 2024-01-01 --end 2024-06-01

    # Run paper trading
    python -m src.bot paper --instrument MNQ

    # Run test trade (instant long MNQ, 5 min, auto-close)
    python -m src.bot test
"""

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from src.broker.simulated import SimulatedBroker
from src.backtest.engine import BacktestEngine
from src.backtest.metrics import compute_metrics, print_report, print_pipeline_funnel, export_trade_log, plot_equity_curve
from src.charting.visualizer import plot_backtest_trades, plot_fvg_zones
from src.paper.paper_trader import PaperTrader
from src.alerts.desktop import DesktopAlert


def load_config(config_dir: str = "config") -> tuple[dict, dict, dict]:
    """Load all YAML config files."""
    config_path = Path(config_dir)

    with open(config_path / "strategy.yaml") as f:
        strategy = yaml.safe_load(f)

    with open(config_path / "risk.yaml") as f:
        risk = yaml.safe_load(f)

    creds_path = config_path / "credentials.yaml"
    if creds_path.exists():
        with open(creds_path) as f:
            credentials = yaml.safe_load(f) or {}
    else:
        credentials = {}

    return strategy, risk, credentials


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("ibapi.client").setLevel(logging.WARNING)
    logging.getLogger("ibapi.wrapper").setLevel(logging.WARNING)


def setup_alerts() -> list:
    """Initialize alert channels. Desktop alerts are always available on macOS."""
    return [DesktopAlert(enabled=True)]


def create_broker(args, strategy, credentials):
    """Create the appropriate broker based on CLI flags."""
    instrument = getattr(args, "instrument", "MNQ")
    spec = strategy.get("instruments", {}).get(instrument, {})
    tick_size = spec.get("tick_size", 0.25)
    slippage_points = tick_size  # 1 tick of slippage

    broker_name = getattr(args, "broker", "sim")
    dry_run = getattr(args, "dry_run", False)

    if broker_name == "ib":
        from src.broker.ib_broker import IBBroker  # lazy import -- ibapi only needed for IB
        ib_config = credentials.get("ib", {})
        return IBBroker(
            host=ib_config.get("host", "127.0.0.1"),
            port=ib_config.get("port", 7497),
            client_id=ib_config.get("client_id", 1),
            dry_run=dry_run,
            contract_override=ib_config.get("contract_override", ""),
        )
    else:
        return SimulatedBroker(slippage_points=slippage_points)


def cmd_backtest(args, strategy, risk, credentials=None):
    """Run backtesting with Databento data."""
    from src.data.databento_feed import DatabentoFeed
    creds = credentials or {}
    api_key = creds.get("databento", {}).get("api_key", "")
    if not api_key:
        logging.error("Databento API key not set. Add it to config/credentials.yaml under databento.api_key")
        sys.exit(1)

    feed = DatabentoFeed(api_key)
    start = datetime.strptime(args.start, "%Y-%m-%d") if args.start else None
    end = datetime.strptime(args.end, "%Y-%m-%d") if args.end else None

    # Download 1s data from Databento
    logging.info(f"Fetching {args.instrument} 1-second data from Databento...")
    data_1s = feed.get_candles(args.instrument, interval="1s", start=start, end=end)

    if data_1s.empty:
        logging.error("No data returned from Databento. Check your date range and API key.")
        sys.exit(1)

    logging.info(f"Got {len(data_1s):,} 1s bars from {data_1s.index[0]} to {data_1s.index[-1]}")

    # Aggregate 1s -> 5m for FVG detection (engine does this internally,
    # but we pass the 1s data as sub-bars for precise entry/exit)
    data_5m = data_1s.resample("5min").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }).dropna()

    logging.info(f"Aggregated to {len(data_5m):,} 5m bars for FVG detection")
    logging.info("Using 1-second sub-bars for entry/exit resolution")

    engine = BacktestEngine(strategy, risk)
    result = engine.run(data_5m, instrument=args.instrument, data_1m=data_1s)

    # Compute and display metrics
    metrics = compute_metrics(result)
    print_report(metrics)
    print_pipeline_funnel(result)

    # Export trade log
    csv_path = export_trade_log(result)
    logging.info(f"Trade log saved: {csv_path}")

    # Plot equity curve
    equity_path = plot_equity_curve(result)
    logging.info(f"Equity curve saved: {equity_path}")

    # Plot trades on chart
    chart_path = plot_backtest_trades(data_5m, result.trades, instrument=args.instrument)
    logging.info(f"Trade chart saved: {chart_path}")

    return metrics


def _create_feed(args, broker):
    """Create the appropriate data feed for the broker type."""
    broker_name = getattr(args, "broker", "sim")
    if broker_name == "ib":
        from src.data.ib_feed import IBDataFeed
        return IBDataFeed(broker._app)
    else:
        logging.error("Paper/test trading requires --broker ib (IB data feed). Sim broker has no data source.")
        sys.exit(1)


def cmd_paper(args, strategy, risk, credentials):
    """Run paper trading."""
    alerts = setup_alerts() if not args.no_alerts else []
    broker = create_broker(args, strategy, credentials)
    feed = _create_feed(args, broker)

    trader = PaperTrader(strategy, risk, broker=broker, feed=feed)
    trader.run(
        instrument=args.instrument,
        interval=strategy["timeframe"]["primary"],
        poll_seconds=args.poll_interval,
        alert_callbacks=alerts,
    )


def cmd_test(args, strategy, risk, credentials):
    """Run a test paper trade -- immediate long, 5 min, auto-close."""
    broker = create_broker(args, strategy, credentials)
    feed = _create_feed(args, broker)
    trader = PaperTrader(strategy, risk, broker=broker, feed=feed)
    trader.run_test()


def main():
    parser = argparse.ArgumentParser(description="FVG Trading Bot")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parser.add_argument("--config-dir", default="config", help="Config directory path")

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Backtest command
    bt = subparsers.add_parser("backtest", help="Run backtesting on Databento data")
    bt.add_argument("--instrument", default="MNQ", choices=["MNQ", "MES", "NQ", "ES"], help="Instrument to trade")
    bt.add_argument("--start", default=None, help="Start date YYYY-MM-DD")
    bt.add_argument("--end", default=None, help="End date YYYY-MM-DD")

    # Paper trading command
    paper = subparsers.add_parser("paper", help="Run paper trading on live data")
    paper.add_argument("--instrument", default="MNQ", choices=["MNQ", "MES", "NQ", "ES"], help="Instrument to trade")
    paper.add_argument("--poll-interval", type=int, default=60, help="Seconds between data polls")
    paper.add_argument("--no-alerts", action="store_true", help="Disable alert notifications")
    paper.add_argument("--broker", default="sim", choices=["sim", "ib"], help="Broker: sim (default) or ib")
    paper.add_argument("--dry-run", action="store_true", help="Log order payloads without sending (requires --broker ib)")

    # Test trade command
    test = subparsers.add_parser("test", help="Run a test paper trade (instant long MNQ, 5 min, auto-close)")
    test.add_argument("--broker", default="sim", choices=["sim", "ib"], help="Broker: sim (default) or ib")
    test.add_argument("--dry-run", action="store_true", help="Log order payloads without sending (requires --broker ib)")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    strategy, risk, credentials = load_config(args.config_dir)

    if args.command == "backtest":
        cmd_backtest(args, strategy, risk, credentials)
    elif args.command == "paper":
        cmd_paper(args, strategy, risk, credentials)
    elif args.command == "test":
        cmd_test(args, strategy, risk, credentials)


if __name__ == "__main__":
    main()
