"""Unit tests for IB broker integration (mocked connections)."""

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch, PropertyMock

import pandas as pd
import pytest

from src.backtest.engine import TradeStatus
from src.broker.base import OrderResult, PositionStatus
from src.broker.ib_connection import IBApp
from src.broker.ib_contract import calculate_front_month, make_mnq_contract, make_mes_contract
from src.broker.ib_broker import IBBroker
from src.strategy.signals import SignalDirection, TradeSignal


# ─── Fixtures ───────────────────────────────────────────

def make_signal(
    direction=SignalDirection.LONG,
    entry=20000.0,
    sl=19980.0,
    tp=20060.0,
    instrument="MNQ",
):
    return TradeSignal(
        direction=direction,
        entry_price=entry,
        stop_loss=sl,
        take_profit=tp,
        sl_distance=abs(entry - sl),
        tp_distance=abs(tp - entry),
        fvg_top=entry + 5,
        fvg_bottom=entry - 5,
        fvg_midpoint=entry,
        timestamp=pd.Timestamp.now(),
        instrument=instrument,
    )


def make_dry_run_broker(**kwargs):
    """Create an IBBroker in dry-run mode (connection mocked)."""
    with patch("src.broker.ib_broker.IBBroker._connect"):
        return IBBroker(dry_run=True, **kwargs)


def make_connected_broker():
    """Create an IBBroker with a mocked IBApp connection."""
    with patch("src.broker.ib_broker.IBBroker._connect"):
        broker = IBBroker(dry_run=False)

    # Mock the app
    broker._app = MagicMock()
    broker._app._order_fills = {}
    broker._app._order_statuses = {}
    return broker


# ─── Front-Month Calculation Tests ─────────────────────

class TestFrontMonthCalculation:
    def test_picks_current_quarter_when_plenty_of_days(self):
        # March 1 — plenty of days left in March
        now = datetime(2026, 3, 1, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202603"

    def test_rolls_to_next_quarter_near_month_end(self):
        # March 25 — only 6 days left, should roll to June
        now = datetime(2026, 3, 25, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202606"

    def test_non_quarterly_month_picks_next(self):
        # April 15 — next quarterly is June
        now = datetime(2026, 4, 15, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202606"

    def test_december_rolls_to_march_next_year(self):
        # December 26 — only 5 days left, should roll to March next year
        now = datetime(2026, 12, 26, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202703"

    def test_september_early_picks_september(self):
        # September 1 — plenty of days
        now = datetime(2026, 9, 1, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202609"

    def test_november_picks_december(self):
        # November 15 — next quarterly is December
        now = datetime(2026, 11, 15, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202612"

    def test_june_end_rolls_to_september(self):
        # June 28 — only 2 days left, roll to September
        now = datetime(2026, 6, 28, tzinfo=timezone.utc)
        assert calculate_front_month(now) == "202609"


# ─── Contract Building Tests ───────────────────────────

class TestContractBuilding:
    def test_make_mnq_contract_defaults(self):
        with patch("src.broker.ib_contract.calculate_front_month", return_value="202606"):
            contract = make_mnq_contract()

        assert contract.symbol == "MNQ"
        assert contract.secType == "FUT"
        assert contract.exchange == "CME"
        assert contract.currency == "USD"
        assert contract.lastTradeDateOrContractMonth == "202606"

    def test_make_mnq_contract_with_override(self):
        contract = make_mnq_contract(expiry="202609")
        assert contract.lastTradeDateOrContractMonth == "202609"

    def test_make_mes_contract_defaults(self):
        with patch("src.broker.ib_contract.calculate_front_month", return_value="202606"):
            contract = make_mes_contract()

        assert contract.symbol == "MES"
        assert contract.secType == "FUT"
        assert contract.exchange == "CME"

    def test_make_mes_contract_with_override(self):
        contract = make_mes_contract(expiry="202612")
        assert contract.lastTradeDateOrContractMonth == "202612"


# ─── IBBroker Dry-Run Tests ───────────────────────────

class TestIBBrokerDryRun:
    def test_open_position_long(self):
        broker = make_dry_run_broker()
        signal = make_signal(direction=SignalDirection.LONG, entry=20000.0)
        result = broker.open_position(signal, contracts=2, commission=14.0)

        assert result.success
        assert result.order_id == "dry-run"
        assert result.fill_price == 20000.0

    def test_open_position_short(self):
        broker = make_dry_run_broker()
        signal = make_signal(direction=SignalDirection.SHORT, entry=20000.0)
        result = broker.open_position(signal, contracts=1, commission=7.0)

        assert result.success
        assert result.fill_price == 20000.0

    def test_close_position(self):
        broker = make_dry_run_broker()
        broker._position_direction = SignalDirection.LONG
        result = broker.close_position(exit_price=20010.0)

        assert result.success
        assert result.order_id == "dry-run-close"

    def test_sync_position_open(self):
        broker = make_dry_run_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 2
        status = broker.sync_position()

        assert status.is_open
        assert status.net_qty == 2

    def test_sync_position_closed(self):
        broker = make_dry_run_broker()
        broker._position_direction = None
        status = broker.sync_position()

        assert not status.is_open

    def test_cancel_all_orders(self):
        broker = make_dry_run_broker()
        assert broker.cancel_all_orders() is True

    def test_contract_override_passed_through(self):
        broker = make_dry_run_broker(contract_override="202609")
        contract = broker._make_contract("MNQ")
        assert contract.lastTradeDateOrContractMonth == "202609"

    def test_mes_instrument(self):
        broker = make_dry_run_broker()
        contract = broker._make_contract("MES")
        assert contract.symbol == "MES"


# ─── IBBroker Connected Tests (mocked IBApp) ──────────

class TestIBBrokerConnected:
    def test_open_position_places_bracket(self):
        broker = make_connected_broker()
        signal = make_signal(direction=SignalDirection.LONG, entry=20000.0, sl=19980.0, tp=20060.0)

        broker._app.place_bracket_order.return_value = {
            "parent_id": 1,
            "tp_id": 2,
            "sl_id": 3,
            "fill_price": 20000.5,
        }

        result = broker.open_position(signal, contracts=2, commission=14.0)

        assert result.success
        assert result.fill_price == 20000.5
        assert result.order_id == "1"

        # Verify bracket was called with correct args
        call_kwargs = broker._app.place_bracket_order.call_args.kwargs
        assert call_kwargs["action"] == "BUY"
        assert call_kwargs["qty"] == 2
        assert call_kwargs["sl_price"] == 19980.0
        assert call_kwargs["tp_price"] == 20060.0

    def test_open_position_short_uses_sell(self):
        broker = make_connected_broker()
        signal = make_signal(direction=SignalDirection.SHORT, entry=20000.0, sl=20020.0, tp=19940.0)

        broker._app.place_bracket_order.return_value = {
            "parent_id": 10,
            "tp_id": 11,
            "sl_id": 12,
            "fill_price": 19999.75,
        }

        result = broker.open_position(signal, contracts=1, commission=7.0)

        assert result.success
        call_kwargs = broker._app.place_bracket_order.call_args.kwargs
        assert call_kwargs["action"] == "SELL"

    def test_open_position_no_fill_returns_failure(self):
        broker = make_connected_broker()
        signal = make_signal()

        broker._app.place_bracket_order.return_value = {
            "parent_id": 1,
            "tp_id": 2,
            "sl_id": 3,
            "fill_price": None,  # Timeout — no fill
        }

        result = broker.open_position(signal, contracts=1, commission=7.0)

        assert not result.success
        assert "not filled" in result.error.lower()

    def test_close_position_liquidates(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 1

        broker._app.liquidate_position.return_value = 20005.0

        result = broker.close_position()

        assert result.success
        assert result.fill_price == 20005.0
        # Should also cancel remaining bracket orders
        broker._app.reqGlobalCancel.assert_called_once()

    def test_close_position_retry_on_failure(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 1

        # First attempt fails, second succeeds
        broker._app.liquidate_position.side_effect = [None, 20003.0]

        with patch("src.broker.ib_broker.time.sleep"):
            result = broker.close_position()

        assert result.success
        assert result.fill_price == 20003.0
        assert broker._app.liquidate_position.call_count == 2

    def test_close_position_all_retries_fail(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 1

        broker._app.liquidate_position.return_value = None

        with patch("src.broker.ib_broker.time.sleep"):
            result = broker.close_position()

        assert not result.success
        assert "3 attempts" in result.error

    def test_close_position_no_position(self):
        broker = make_connected_broker()
        broker._position_direction = None

        result = broker.close_position()
        assert not result.success

    def test_sync_position_open(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 2

        broker._app.request_positions.return_value = [
            {"symbol": "MNQ", "sec_type": "FUT", "position": 2, "avg_cost": 20000.0},
        ]

        status = broker.sync_position()

        assert status.is_open
        assert status.net_qty == 2

    def test_sync_position_closed_sl(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._bracket_ids = {"parent_id": 1, "tp_id": 2, "sl_id": 3}

        # No positions found
        broker._app.request_positions.return_value = []

        # SL order filled
        broker._app.get_order_status.side_effect = lambda oid: "Filled" if oid == 3 else "Cancelled"
        broker._app._order_fills = {3: {"fill_price": 19980.0}}

        status = broker.sync_position()

        assert not status.is_open
        assert status.exit_reason == TradeStatus.CLOSED_SL
        assert status.exit_price == 19980.0

    def test_sync_position_closed_tp(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._bracket_ids = {"parent_id": 1, "tp_id": 2, "sl_id": 3}

        broker._app.request_positions.return_value = []

        # TP order filled
        broker._app.get_order_status.side_effect = lambda oid: "Filled" if oid == 2 else "Cancelled"
        broker._app._order_fills = {2: {"fill_price": 20060.0}}

        status = broker.sync_position()

        assert not status.is_open
        assert status.exit_reason == TradeStatus.CLOSED_TP
        assert status.exit_price == 20060.0

    def test_sync_position_error_assumes_open(self):
        broker = make_connected_broker()
        broker._position_direction = SignalDirection.LONG
        broker._entry_qty = 1

        broker._app.request_positions.side_effect = Exception("Connection lost")

        status = broker.sync_position()

        assert status.is_open  # Assumes still open on error

    def test_cancel_all_orders(self):
        broker = make_connected_broker()
        assert broker.cancel_all_orders() is True
        broker._app.reqGlobalCancel.assert_called_once()

    def test_cancel_all_orders_error(self):
        broker = make_connected_broker()
        broker._app.reqGlobalCancel.side_effect = Exception("Not connected")
        assert broker.cancel_all_orders() is False


# ─── IBBroker Market Data Tests ──────────────────────

class TestIBBrokerMarketData:
    def test_returns_none_when_no_app(self):
        broker = make_dry_run_broker()
        broker._app = None
        assert broker.get_latest_price("MNQ") is None

    def test_returns_none_when_disconnected(self):
        broker = make_dry_run_broker()
        broker._app = MagicMock()
        broker._app.is_connected.return_value = False
        assert broker.get_latest_price("MNQ") is None

    def test_subscribes_on_first_call(self):
        broker = make_connected_broker()
        broker._app.is_connected.return_value = True
        broker._app.subscribe_market_data.return_value = 9000
        broker._app.get_tick_price.return_value = 20100.0

        price = broker.get_latest_price("MNQ")

        assert price == 20100.0
        broker._app.subscribe_market_data.assert_called_once()
        assert broker._market_data_ticker_ids["MNQ"] == 9000

    def test_reuses_subscription_on_second_call(self):
        broker = make_connected_broker()
        broker._app.is_connected.return_value = True
        broker._app.subscribe_market_data.return_value = 9000
        broker._app.get_tick_price.return_value = 20100.0

        broker.get_latest_price("MNQ")
        broker.get_latest_price("MNQ")

        # Only subscribed once
        broker._app.subscribe_market_data.assert_called_once()
        assert broker._app.get_tick_price.call_count == 2

    def test_separate_subscriptions_per_instrument(self):
        broker = make_connected_broker()
        broker._app.is_connected.return_value = True
        broker._app.subscribe_market_data.side_effect = [9000, 9001]
        broker._app.get_tick_price.return_value = 5000.0

        broker.get_latest_price("MNQ")
        broker.get_latest_price("MES")

        assert broker._app.subscribe_market_data.call_count == 2
        assert broker._market_data_ticker_ids["MNQ"] == 9000
        assert broker._market_data_ticker_ids["MES"] == 9001

    def test_returns_none_when_no_ticks(self):
        broker = make_connected_broker()
        broker._app.is_connected.return_value = True
        broker._app.subscribe_market_data.return_value = 9000
        broker._app.get_tick_price.return_value = None

        assert broker.get_latest_price("MNQ") is None


# ─── IBApp Market Data Tests ─────────────────────────

class TestIBAppMarketData:
    def _make_app(self):
        """Create an IBApp without connecting."""
        with patch.object(IBApp, "__init__", lambda self, *a, **kw: None):
            app = IBApp.__new__(IBApp)
        app._tick_data = {}
        app._tick_events = {}
        app._next_ticker_id = 9000
        app._ticker_lock = __import__("threading").Lock()
        return app

    def test_tick_price_stores_last(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        app._tick_events[9000] = __import__("threading").Event()
        app.tickPrice(9000, 4, 20100.50, None)  # tickType 4 = last
        assert app._tick_data[9000]["last"] == 20100.50

    def test_tick_price_stores_bid(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        app._tick_events[9000] = __import__("threading").Event()
        app.tickPrice(9000, 1, 20099.75, None)  # tickType 1 = bid
        assert app._tick_data[9000]["bid"] == 20099.75

    def test_tick_price_stores_ask(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        app._tick_events[9000] = __import__("threading").Event()
        app.tickPrice(9000, 2, 20100.25, None)  # tickType 2 = ask
        assert app._tick_data[9000]["ask"] == 20100.25

    def test_tick_price_ignores_negative(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        app._tick_events[9000] = __import__("threading").Event()
        app.tickPrice(9000, 4, -1.0, None)
        assert "last" not in app._tick_data[9000]

    def test_tick_price_ignores_zero(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        app._tick_events[9000] = __import__("threading").Event()
        app.tickPrice(9000, 4, 0.0, None)
        assert "last" not in app._tick_data[9000]

    def test_tick_price_sets_event(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        event = __import__("threading").Event()
        app._tick_events[9000] = event
        assert not event.is_set()
        app.tickPrice(9000, 4, 20100.0, None)
        assert event.is_set()

    def test_get_tick_price_prefers_last(self):
        app = self._make_app()
        app._tick_data[9000] = {"last": 20100.0, "bid": 20099.0, "ask": 20101.0}
        assert app.get_tick_price(9000) == 20100.0

    def test_get_tick_price_falls_back_to_midpoint(self):
        app = self._make_app()
        app._tick_data[9000] = {"bid": 20099.0, "ask": 20101.0}
        assert app.get_tick_price(9000) == 20100.0

    def test_get_tick_price_returns_none_when_empty(self):
        app = self._make_app()
        app._tick_data[9000] = {}
        assert app.get_tick_price(9000) is None

    def test_get_tick_price_returns_none_for_unknown_ticker(self):
        app = self._make_app()
        assert app.get_tick_price(9999) is None
