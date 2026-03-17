"""Interactive Brokers broker implementation.

Places real bracket orders on IB via the ibapi library.
Supports MNQ/MES micro futures on paper or live accounts.
"""

import logging
import time

from src.backtest.engine import TradeStatus
from src.broker.base import Broker, OrderResult, PositionStatus
from src.broker.ib_connection import IBApp
from src.broker.ib_contract import make_mnq_contract, make_mes_contract, make_nq_contract, make_es_contract
from src.strategy.signals import SignalDirection, TradeSignal

logger = logging.getLogger(__name__)

LIQUIDATE_MAX_RETRIES = 3
LIQUIDATE_RETRY_DELAY = 5  # seconds


class IBBroker(Broker):
    """Broker that places real orders on Interactive Brokers via ibapi.

    Uses IBApp for the async→sync bridge. Supports bracket orders
    (parent MKT + TP LMT + SL STP), position sync via reqPositions,
    and liquidation with retry logic.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 7497,
        client_id: int = 1,
        dry_run: bool = False,
        contract_override: str = "",
    ):
        self._host = host
        self._port = port
        self._client_id = client_id
        self._dry_run = dry_run
        self._contract_override = contract_override

        # IB connection
        self._app: IBApp | None = None

        # Position tracking
        self._position_direction: SignalDirection | None = None
        self._bracket_ids: dict | None = None  # {parent_id, tp_id, sl_id}
        self._entry_qty: int = 0
        self._last_instrument: str = "MNQ"

        # Market data subscriptions: instrument -> ticker_id
        self._market_data_ticker_ids: dict[str, int] = {}

        if not self._dry_run:
            self._connect()

    def _connect(self):
        """Establish connection to TWS."""
        self._app = IBApp(self._host, self._port, self._client_id)
        try:
            self._app.connect_and_run()
        except ConnectionError as e:
            raise ConnectionError(
                f"Cannot connect to TWS on {self._host}:{self._port}. "
                "Ensure TWS/Gateway is running with API access enabled."
            ) from e

    def _make_contract(self, instrument: str):
        """Build an IB Contract for the given instrument."""
        expiry = self._contract_override
        if instrument.upper() == "NQ":
            return make_nq_contract(expiry=expiry)
        elif instrument.upper() == "ES":
            return make_es_contract(expiry=expiry)
        elif instrument.upper() == "MES":
            return make_mes_contract(expiry=expiry)
        return make_mnq_contract(expiry=expiry)

    def open_position(
        self,
        signal: TradeSignal,
        contracts: int,
        commission: float,
    ) -> OrderResult:
        """Place a bracket order: Market entry + TP Limit + SL Stop.

        Args:
            signal: Trade signal with entry, SL, TP levels.
            contracts: Number of contracts to trade.
            commission: Round-trip commission (tracked, not sent to API).

        Returns:
            OrderResult with fill price if successful.
        """
        self._last_instrument = signal.instrument
        contract = self._make_contract(signal.instrument)
        action = "BUY" if signal.direction == SignalDirection.LONG else "SELL"

        if self._dry_run:
            exit_action = "SELL" if action == "BUY" else "BUY"
            logger.info("DRY RUN — IB bracket order:")
            logger.info("  Action: %s %d %s", action, contracts, signal.instrument)
            logger.info("  Entry: Market")
            logger.info("  SL: %s STP @ %.2f", exit_action, signal.stop_loss)
            logger.info("  TP: %s LMT @ %.2f", exit_action, signal.take_profit)
            logger.info("  Contract: %s %s", contract.symbol, contract.lastTradeDateOrContractMonth)

            self._position_direction = signal.direction
            self._entry_qty = contracts
            return OrderResult(
                success=True,
                order_id="dry-run",
                fill_price=signal.entry_price,
            )

        try:
            result = self._app.place_bracket_order(
                contract=contract,
                action=action,
                qty=contracts,
                sl_price=signal.stop_loss,
                tp_price=signal.take_profit,
            )
        except Exception as e:
            logger.error("Failed to place bracket order: %s", e)
            return OrderResult(success=False, error=str(e))

        if result["fill_price"] is None:
            error_msg = "Entry order not filled within timeout"
            logger.error(error_msg)
            return OrderResult(success=False, error=error_msg)

        self._position_direction = signal.direction
        self._bracket_ids = result
        self._entry_qty = contracts

        logger.info(
            "IB bracket filled: %s %d %s @ %.2f (parent=%d, TP=%d, SL=%d)",
            action, contracts, signal.instrument, result["fill_price"],
            result["parent_id"], result["tp_id"], result["sl_id"],
        )

        return OrderResult(
            success=True,
            order_id=str(result["parent_id"]),
            fill_price=result["fill_price"],
        )

    def close_position(self, exit_price: float | None = None) -> OrderResult:
        """Liquidate the current position with retry logic.

        Places a market order in the opposite direction, then
        cancels remaining bracket orders.

        Args:
            exit_price: Ignored — exchange determines the fill.

        Returns:
            OrderResult with fill price.
        """
        if self._dry_run:
            logger.info("DRY RUN — close IB position")
            self._position_direction = None
            self._bracket_ids = None
            return OrderResult(success=True, order_id="dry-run-close", fill_price=exit_price or 0.0)

        if self._position_direction is None:
            return OrderResult(success=False, error="No position to close")

        # Determine close direction
        contract = self._make_contract(self._last_instrument)
        close_action = "SELL" if self._position_direction == SignalDirection.LONG else "BUY"

        for attempt in range(1, LIQUIDATE_MAX_RETRIES + 1):
            try:
                fill_price = self._app.liquidate_position(
                    contract=contract,
                    action=close_action,
                    qty=self._entry_qty,
                )

                if fill_price is not None:
                    # Cancel remaining bracket orders
                    self.cancel_all_orders()

                    self._position_direction = None
                    self._bracket_ids = None
                    logger.info("IB position closed @ %.2f", fill_price)
                    return OrderResult(success=True, order_id="liquidate", fill_price=fill_price)
                else:
                    logger.warning(
                        "Liquidate attempt %d/%d — no fill received",
                        attempt, LIQUIDATE_MAX_RETRIES,
                    )
            except Exception as e:
                logger.warning(
                    "Liquidate attempt %d/%d error: %s",
                    attempt, LIQUIDATE_MAX_RETRIES, e,
                )

            if attempt < LIQUIDATE_MAX_RETRIES:
                time.sleep(LIQUIDATE_RETRY_DELAY)

        error = f"Failed to liquidate after {LIQUIDATE_MAX_RETRIES} attempts"
        logger.error("URGENT: %s", error)
        return OrderResult(success=False, error=error)

    def sync_position(self, latest_bar=None) -> PositionStatus:
        """Check current position state via reqPositions.

        Polls IB for all positions. If no matching position found,
        checks order statuses to determine SL vs TP exit.

        Args:
            latest_bar: Ignored — state comes from IB.

        Returns:
            PositionStatus with current state.
        """
        if self._dry_run:
            if self._position_direction is not None:
                return PositionStatus(is_open=True, net_qty=self._entry_qty or 1)
            return PositionStatus(is_open=False)

        if self._position_direction is None:
            return PositionStatus(is_open=False)

        try:
            positions = self._app.request_positions()
        except Exception as e:
            logger.warning("Position sync error: %s — assuming still open", e)
            return PositionStatus(is_open=True, net_qty=self._entry_qty or 1)

        # Check for active futures position
        for pos in positions:
            if pos["sec_type"] == "FUT" and pos["position"] != 0:
                net_qty = abs(int(pos["position"]))

                # Check if bracket orders were cancelled while position is still open
                if self._bracket_ids:
                    tp_id = self._bracket_ids.get("tp_id")
                    sl_id = self._bracket_ids.get("sl_id")
                    sl_cancelled = sl_id and self._app.is_order_cancelled(sl_id)
                    tp_cancelled = tp_id and self._app.is_order_cancelled(tp_id)
                    if sl_cancelled:
                        logger.warning("DANGER: Stop loss %d CANCELLED — position UNPROTECTED", sl_id)
                    if tp_cancelled:
                        logger.warning("Take profit %d CANCELLED", tp_id)

                return PositionStatus(is_open=True, net_qty=net_qty)

        # Position is gone — determine why
        exit_reason, exit_price = self._determine_exit_reason()
        self._position_direction = None
        self._bracket_ids = None

        return PositionStatus(
            is_open=False,
            exit_price=exit_price,
            exit_reason=exit_reason,
        )

    def _determine_exit_reason(self) -> tuple[TradeStatus, float | None]:
        """Check bracket order statuses to determine SL vs TP fill."""
        if not self._bracket_ids:
            return TradeStatus.CLOSED_FLATTEN, None

        tp_id = self._bracket_ids.get("tp_id")
        sl_id = self._bracket_ids.get("sl_id")

        # Check TP order status
        tp_status = self._app.get_order_status(tp_id) if tp_id else None
        sl_status = self._app.get_order_status(sl_id) if sl_id else None

        if sl_status == "Filled":
            fill_info = self._app._order_fills.get(sl_id, {})
            fill_price = fill_info.get("fill_price")
            logger.info("Bracket SL filled @ %.2f", fill_price or 0)
            return TradeStatus.CLOSED_SL, fill_price

        if tp_status == "Filled":
            fill_info = self._app._order_fills.get(tp_id, {})
            fill_price = fill_info.get("fill_price")
            logger.info("Bracket TP filled @ %.2f", fill_price or 0)
            return TradeStatus.CLOSED_TP, fill_price

        # Fallback: check if any bracket order had a fill recorded despite non-Filled status
        for oid in [sl_id, tp_id]:
            if oid and oid in self._app._order_fills:
                fill_price = self._app._order_fills[oid].get("fill_price")
                if fill_price is not None:
                    logger.warning(
                        "Bracket order %d has fill data (%.2f) despite status '%s'",
                        oid, fill_price, self._app.get_order_status(oid),
                    )
                    return TradeStatus.CLOSED_FLATTEN, fill_price

        logger.warning(
            "Could not determine exit — TP status: %s, SL status: %s",
            tp_status, sl_status,
        )
        return TradeStatus.CLOSED_FLATTEN, None

    def cancel_all_orders(self) -> bool:
        """Cancel all open orders via reqGlobalCancel."""
        if self._dry_run:
            logger.info("DRY RUN — cancel all IB orders")
            return True

        try:
            self._app.reqGlobalCancel()
            logger.info("All IB orders cancelled")
            return True
        except Exception as e:
            logger.error("Cancel all orders error: %s", e)
            return False

    def get_latest_price(self, instrument: str) -> float | None:
        """Get the latest streaming price from IB market data.

        Lazy-subscribes on first call per instrument. Returns None
        if not connected or no ticks received yet.
        """
        if self._app is None or not self._app.is_connected():
            return None

        # Lazy subscribe on first call for this instrument
        if instrument not in self._market_data_ticker_ids:
            contract = self._make_contract(instrument)
            try:
                ticker_id = self._app.subscribe_market_data(contract)
                self._market_data_ticker_ids[instrument] = ticker_id
            except Exception as e:
                logger.warning("Failed to subscribe market data for %s: %s", instrument, e)
                return None

        ticker_id = self._market_data_ticker_ids[instrument]
        return self._app.get_tick_price(ticker_id)
