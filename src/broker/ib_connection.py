"""IB API connection wrapper — bridges async callbacks to sync interface.

IBApp runs the IB message loop in a daemon thread and uses
threading.Event objects to block callers until callbacks fire.
All public methods are synchronous and thread-safe.
"""

import logging
import threading
import time

from ibapi.client import EClient
from ibapi.contract import Contract
from ibapi.execution import Execution
from ibapi.order import Order
from ibapi.wrapper import EWrapper

logger = logging.getLogger(__name__)

CALLBACK_TIMEOUT = 30  # seconds — prevents hanging if TWS disconnects
RECONNECT_DELAY = 5    # seconds between reconnect attempts
MAX_RECONNECT_ATTEMPTS = 3


class IBApp(EWrapper, EClient):
    """Synchronous wrapper around IB's callback-based API.

    Runs app.run() in a daemon thread. Uses threading.Event to
    block until callbacks fire. All public methods return results
    directly (no callbacks exposed to callers).
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 7497, client_id: int = 1):
        EWrapper.__init__(self)
        EClient.__init__(self, wrapper=self)

        self._host = host
        self._port = port
        self._client_id = client_id

        # Order ID management
        self._next_valid_id: int | None = None
        self._id_event = threading.Event()
        self._id_lock = threading.Lock()

        # Order tracking
        self._order_fills: dict[int, dict] = {}  # order_id -> fill info
        self._order_events: dict[int, threading.Event] = {}
        self._order_statuses: dict[int, str] = {}  # order_id -> status string

        # Position tracking
        self._positions: list[dict] = []
        self._position_event = threading.Event()

        # Connection state
        self._connected = False
        self._msg_thread: threading.Thread | None = None

        # Market data streaming
        self._tick_data: dict[int, dict] = {}       # tickerId -> {bid, ask, last}
        self._tick_events: dict[int, threading.Event] = {}
        self._next_ticker_id = 9000
        self._ticker_lock = threading.Lock()

        # Cancelled order tracking
        self._cancelled_order_ids: set[int] = set()

        # Market data warning dedup
        self._market_data_warned: set[int] = set()

        # Historical data
        self._hist_bars: dict[int, list] = {}
        self._hist_events: dict[int, threading.Event] = {}
        self._next_hist_id = 8000
        self._hist_lock = threading.Lock()

    def connect_and_run(self):
        """Connect to TWS and start the message loop in a daemon thread."""
        logger.info("Connecting to IB TWS at %s:%d (clientId=%d)", self._host, self._port, self._client_id)

        self.connect(self._host, self._port, self._client_id)

        # Start message loop in daemon thread
        self._msg_thread = threading.Thread(target=self.run, daemon=True, name="ib-msg-loop")
        self._msg_thread.start()

        # Wait for nextValidId callback (confirms connection)
        if not self._id_event.wait(timeout=CALLBACK_TIMEOUT):
            raise ConnectionError(
                f"Cannot connect to TWS on {self._host}:{self._port}. "
                "Ensure TWS is running with API access enabled on this port."
            )

        self._connected = True
        logger.info("Connected to IB TWS. Next valid order ID: %d", self._next_valid_id)

        # Fall back to delayed data if real-time market data isn't subscribed
        self.reqMarketDataType(3)

    # ─── EWrapper Callbacks ────────────────────────────────

    def nextValidId(self, orderId: int):
        """Called by IB on connect — provides the starting order ID."""
        self._next_valid_id = orderId
        self._id_event.set()
        logger.debug("nextValidId: %d", orderId)

    def orderStatus(
        self, orderId, status, filled, remaining,
        avgFillPrice, permId, parentId, lastFillPrice,
        clientId, whyHeld, mktCapPrice,
    ):
        """Called by IB when order status changes."""
        logger.debug(
            "orderStatus: orderId=%d status=%s filled=%s avgFill=%.2f",
            orderId, status, filled, avgFillPrice,
        )

        self._order_statuses[orderId] = status

        if status == "Filled":
            self._order_fills[orderId] = {
                "fill_price": avgFillPrice,
                "filled_qty": filled,
                "status": status,
            }
            # Signal the event for this order
            event = self._order_events.get(orderId)
            if event:
                event.set()

    def execDetails(self, reqId, contract, execution: Execution):
        """Called by IB with execution details after a fill."""
        logger.debug(
            "execDetails: orderId=%d avgPrice=%.2f shares=%s side=%s",
            execution.orderId, execution.avgPrice, execution.shares, execution.side,
        )

        self._order_fills[execution.orderId] = {
            "fill_price": execution.avgPrice,
            "filled_qty": execution.shares,
            "status": "Filled",
        }

    def position(self, account, contract, pos, avgCost):
        """Called by IB for each position when reqPositions() is active."""
        self._positions.append({
            "account": account,
            "symbol": contract.symbol,
            "sec_type": contract.secType,
            "exchange": contract.exchange,
            "expiry": contract.lastTradeDateOrContractMonth,
            "position": pos,
            "avg_cost": avgCost,
        })

    def positionEnd(self):
        """Called by IB after all positions have been reported."""
        self._position_event.set()

    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        """Called by IB on errors and informational messages."""
        # Codes < 2000 are informational, not errors
        # 2104, 2106, 2158 are "connection is OK" status messages
        info_codes = {2104, 2106, 2108, 2158}
        if errorCode == 202:
            logger.warning("IB order CANCELLED (orderId=%d): %s", reqId, errorString)
            self._cancelled_order_ids.add(reqId)
            self._order_statuses[reqId] = "Cancelled"
        elif errorCode in info_codes:
            logger.debug("IB status %d: %s", errorCode, errorString)
        elif errorCode < 2000:
            logger.info("IB status %d: %s", errorCode, errorString)
        else:
            logger.error("IB error %d (reqId=%d): %s", errorCode, reqId, errorString)

    def connectionClosed(self):
        """Called by IB when the connection drops."""
        self._connected = False
        logger.warning("IB connection closed")

    def tickPrice(self, reqId, tickType, price, attrib):
        """Called by IB with streaming price updates.

        tickType: 1=bid, 2=ask, 4=last
        """
        if price <= 0:
            return

        field_map = {1: "bid", 2: "ask", 4: "last"}
        field = field_map.get(tickType)
        if field is None:
            return

        if reqId not in self._tick_data:
            self._tick_data[reqId] = {}

        self._tick_data[reqId][field] = price
        logger.debug("tickPrice: reqId=%d %s=%.2f", reqId, field, price)

        # Signal first tick arrival
        event = self._tick_events.get(reqId)
        if event and not event.is_set():
            event.set()

    def historicalData(self, reqId, bar):
        """Called by IB for each bar in a historical data response."""
        if reqId not in self._hist_bars:
            self._hist_bars[reqId] = []
        self._hist_bars[reqId].append({
            "date": bar.date, "open": bar.open, "high": bar.high,
            "low": bar.low, "close": bar.close, "volume": int(bar.volume),
        })

    def historicalDataEnd(self, reqId, start, end):
        """Called by IB when all historical bars have been delivered."""
        event = self._hist_events.get(reqId)
        if event:
            event.set()

    # ─── Synchronous Public Methods ────────────────────────

    def _next_order_id(self) -> int:
        """Get the next order ID (thread-safe increment)."""
        with self._id_lock:
            oid = self._next_valid_id
            self._next_valid_id += 1
            return oid

    def place_bracket_order(
        self,
        contract: Contract,
        action: str,
        qty: int,
        sl_price: float,
        tp_price: float,
    ) -> dict:
        """Place a bracket order (parent MKT + TP LMT + SL STP).

        Uses IB's parent/child order pattern:
        - Parent: Market order (transmit=False)
        - TP child: Limit order (transmit=False)
        - SL child: Stop order (transmit=True — fires the whole group)

        Args:
            contract: IB Contract object.
            action: "BUY" or "SELL".
            qty: Number of contracts.
            sl_price: Stop loss price.
            tp_price: Take profit price.

        Returns:
            Dict with parent_id, tp_id, sl_id, fill_price.
            On failure, fill_price is None.
        """
        exit_action = "SELL" if action == "BUY" else "BUY"

        parent_id = self._next_order_id()
        tp_id = self._next_order_id()
        sl_id = self._next_order_id()

        # Parent order — Market entry
        parent = Order()
        parent.orderId = parent_id
        parent.action = action
        parent.orderType = "MKT"
        parent.totalQuantity = qty
        parent.tif = "GTC"
        parent.transmit = False  # Hold until children are ready
        parent.eTradeOnly = False
        parent.firmQuoteOnly = False

        # Take profit — Limit order
        tp_order = Order()
        tp_order.orderId = tp_id
        tp_order.action = exit_action
        tp_order.orderType = "LMT"
        tp_order.totalQuantity = qty
        tp_order.lmtPrice = tp_price
        tp_order.parentId = parent_id
        tp_order.tif = "GTC"
        tp_order.transmit = False
        tp_order.eTradeOnly = False
        tp_order.firmQuoteOnly = False

        # Stop loss — Stop order
        sl_order = Order()
        sl_order.orderId = sl_id
        sl_order.action = exit_action
        sl_order.orderType = "STP"
        sl_order.totalQuantity = qty
        sl_order.auxPrice = sl_price
        sl_order.parentId = parent_id
        sl_order.tif = "GTC"
        sl_order.transmit = True  # Fires the entire bracket group
        sl_order.eTradeOnly = False
        sl_order.firmQuoteOnly = False

        # Set up event to wait for parent fill
        fill_event = threading.Event()
        self._order_events[parent_id] = fill_event

        # Place all three orders
        self.placeOrder(parent_id, contract, parent)
        self.placeOrder(tp_id, contract, tp_order)
        self.placeOrder(sl_id, contract, sl_order)

        logger.info(
            "Bracket placed: %s %d @ MKT (parent=%d, TP=%d @ %.2f, SL=%d @ %.2f)",
            action, qty, parent_id, tp_id, tp_price, sl_id, sl_price,
        )

        # Wait for parent fill
        if fill_event.wait(timeout=CALLBACK_TIMEOUT):
            fill_info = self._order_fills.get(parent_id, {})
            fill_price = fill_info.get("fill_price")
        else:
            logger.warning("Timeout waiting for parent order %d fill", parent_id)
            fill_price = None

        return {
            "parent_id": parent_id,
            "tp_id": tp_id,
            "sl_id": sl_id,
            "fill_price": fill_price,
        }

    def request_positions(self) -> list[dict]:
        """Request all positions and wait for positionEnd callback.

        Returns:
            List of position dicts with symbol, position, avg_cost, etc.
        """
        self._positions = []
        self._position_event.clear()

        self.reqPositions()

        if not self._position_event.wait(timeout=CALLBACK_TIMEOUT):
            logger.warning("Timeout waiting for position data")

        return list(self._positions)

    def liquidate_position(
        self,
        contract: Contract,
        action: str,
        qty: int,
    ) -> float | None:
        """Place a market order to close a position.

        Args:
            contract: IB Contract for the position.
            action: "BUY" or "SELL" (opposite of position direction).
            qty: Number of contracts to close.

        Returns:
            Fill price, or None on timeout/failure.
        """
        order_id = self._next_order_id()

        order = Order()
        order.orderId = order_id
        order.action = action
        order.orderType = "MKT"
        order.totalQuantity = qty
        order.transmit = True
        order.eTradeOnly = False
        order.firmQuoteOnly = False

        fill_event = threading.Event()
        self._order_events[order_id] = fill_event

        self.placeOrder(order_id, contract, order)
        logger.info("Liquidation order placed: %s %d (orderId=%d)", action, qty, order_id)

        if fill_event.wait(timeout=CALLBACK_TIMEOUT):
            fill_info = self._order_fills.get(order_id, {})
            return fill_info.get("fill_price")

        logger.warning("Timeout waiting for liquidation fill (orderId=%d)", order_id)
        return None

    def get_order_status(self, order_id: int) -> str | None:
        """Get the last known status of an order."""
        return self._order_statuses.get(order_id)

    def is_order_cancelled(self, order_id: int) -> bool:
        """Check if an order was cancelled (error 202)."""
        return order_id in self._cancelled_order_ids

    def is_connected(self) -> bool:
        """Check if connection to TWS is active."""
        return self._connected

    # ─── Market Data Streaming ─────────────────────────────

    def subscribe_market_data(self, contract: Contract) -> int:
        """Subscribe to streaming market data for a contract.

        Calls reqMktData and waits up to 10s for the first tick.

        Returns:
            Ticker ID for use with get_tick_price/unsubscribe_market_data.
        """
        with self._ticker_lock:
            ticker_id = self._next_ticker_id
            self._next_ticker_id += 1

        self._tick_data[ticker_id] = {}
        event = threading.Event()
        self._tick_events[ticker_id] = event

        # "" = generic ticks, False = not snapshot, False = no regulatory snapshot
        self.reqMktData(ticker_id, contract, "", False, False, [])

        logger.info(
            "Subscribed to market data: tickerId=%d symbol=%s",
            ticker_id, contract.symbol,
        )

        # Wait for first tick
        if not event.wait(timeout=10):
            if ticker_id not in self._market_data_warned:
                logger.warning("No market data for tickerId=%d — using candle close fallback", ticker_id)
                self._market_data_warned.add(ticker_id)

        return ticker_id

    def get_tick_price(self, ticker_id: int) -> float | None:
        """Get the latest price for a ticker subscription.

        Prefers Last price. Falls back to bid/ask midpoint.

        Returns:
            Price as float, or None if no ticks received.
        """
        ticks = self._tick_data.get(ticker_id)
        if not ticks:
            return None

        if "last" in ticks:
            return ticks["last"]

        bid = ticks.get("bid")
        ask = ticks.get("ask")
        if bid is not None and ask is not None:
            return (bid + ask) / 2

        return None

    def unsubscribe_market_data(self, ticker_id: int):
        """Cancel a market data subscription and clean up."""
        self.cancelMktData(ticker_id)
        self._tick_data.pop(ticker_id, None)
        self._tick_events.pop(ticker_id, None)
        logger.info("Unsubscribed market data: tickerId=%d", ticker_id)

    def get_historical_bars(self, contract, end_datetime="", duration="1 D",
                            bar_size="5 mins", what_to_show="TRADES", use_rth=0):
        """Request historical bars synchronously. Returns list of bar dicts."""
        with self._hist_lock:
            req_id = self._next_hist_id
            self._next_hist_id += 1

        self._hist_bars[req_id] = []
        event = threading.Event()
        self._hist_events[req_id] = event

        self.reqHistoricalData(req_id, contract, end_datetime, duration,
                               bar_size, what_to_show, use_rth,
                               formatDate=1, keepUpToDate=False, chartOptions=[])

        if not event.wait(timeout=CALLBACK_TIMEOUT):
            logger.warning("Timeout waiting for historical data (reqId=%d)", req_id)

        bars = self._hist_bars.pop(req_id, [])
        self._hist_events.pop(req_id, None)
        return bars
