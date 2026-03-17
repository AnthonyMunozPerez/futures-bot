"""One-click IB LIVE paper test. Places a REAL trade on TWS paper account.
Make sure TWS is running before you press Play."""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.bot import load_config, setup_logging, create_broker
from src.data.ib_feed import IBDataFeed
from src.paper.paper_trader import PaperTrader

setup_logging()

strategy, risk, credentials = load_config()

class Args:
    broker = "ib"
    dry_run = False
    instrument = "MNQ"

broker = create_broker(Args(), strategy, credentials)
feed = IBDataFeed(broker._app)
trader = PaperTrader(strategy, risk, broker=broker, feed=feed)
trader.run_test()
