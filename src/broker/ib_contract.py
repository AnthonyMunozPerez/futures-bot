"""IB contract definitions for micro futures.

Builds ibapi Contract objects for MNQ/MES with automatic
front-month expiry calculation (quarterly: H/M/U/Z).
"""

from datetime import datetime, timezone, timedelta

from ibapi.contract import Contract


# Quarterly futures months: March, June, September, December
_QUARTERLY_MONTHS = [3, 6, 9, 12]
_FRONT_MONTH_BUFFER_DAYS = 7


def calculate_front_month(now: datetime | None = None) -> str:
    """Return the front-month expiry as YYYYMM string.

    Picks the next quarterly month (H/M/U/Z) that is more than
    7 days away. If current month is quarterly but within 7 days
    of month end, rolls to the next quarter.

    Args:
        now: Override for current time (for testing). Defaults to UTC now.

    Returns:
        Expiry string like "202606".
    """
    if now is None:
        now = datetime.now(timezone.utc)

    year = now.year

    for _cycle in range(2):  # At most wrap into next year
        for month in _QUARTERLY_MONTHS:
            if year < now.year or (year == now.year and month < now.month):
                continue

            # First day of the expiry month
            expiry_start = datetime(year, month, 1, tzinfo=timezone.utc)

            # Contract is viable if expiry month starts > buffer days from now
            # For the current month, check if we have > 7 days left in the month
            if month == now.month and year == now.year:
                # We're in a quarterly month — check days remaining
                if month == 12:
                    next_month_start = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
                else:
                    next_month_start = datetime(year, month + 1, 1, tzinfo=timezone.utc)
                days_left = (next_month_start - now).days
                if days_left > _FRONT_MONTH_BUFFER_DAYS:
                    return f"{year}{month:02d}"
                # Too close to expiry, skip to next quarter
                continue

            if expiry_start > now:
                return f"{year}{month:02d}"

        # Wrap to next year
        year += 1

    # Fallback (should never reach here)
    return f"{now.year}{_QUARTERLY_MONTHS[0]:02d}"


def make_mnq_contract(expiry: str = "") -> Contract:
    """Create an IB Contract for Micro E-mini Nasdaq (MNQ).

    Args:
        expiry: Optional expiry override as "YYYYMM" (e.g., "202606").
                If empty, calculates the current front-month.

    Returns:
        Configured ibapi Contract object.
    """
    contract = Contract()
    contract.symbol = "MNQ"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"
    contract.lastTradeDateOrContractMonth = expiry or calculate_front_month()
    return contract


def make_nq_contract(expiry: str = "") -> Contract:
    """Create an IB Contract for E-mini Nasdaq 100 (NQ).

    Args:
        expiry: Optional expiry override as "YYYYMM" (e.g., "202606").
                If empty, calculates the current front-month.

    Returns:
        Configured ibapi Contract object.
    """
    contract = Contract()
    contract.symbol = "NQ"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"
    contract.lastTradeDateOrContractMonth = expiry or calculate_front_month()
    return contract


def make_es_contract(expiry: str = "") -> Contract:
    """Create an IB Contract for E-mini S&P 500 (ES)."""
    contract = Contract()
    contract.symbol = "ES"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"
    contract.lastTradeDateOrContractMonth = expiry or calculate_front_month()
    return contract


def make_mes_contract(expiry: str = "") -> Contract:
    """Create an IB Contract for Micro E-mini S&P 500 (MES).

    Args:
        expiry: Optional expiry override as "YYYYMM" (e.g., "202606").
                If empty, calculates the current front-month.

    Returns:
        Configured ibapi Contract object.
    """
    contract = Contract()
    contract.symbol = "MES"
    contract.secType = "FUT"
    contract.exchange = "CME"
    contract.currency = "USD"
    contract.lastTradeDateOrContractMonth = expiry or calculate_front_month()
    return contract
