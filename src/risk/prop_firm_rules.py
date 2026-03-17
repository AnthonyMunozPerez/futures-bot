"""Apex 50k prop firm rules engine.

Enforces hard limits that protect the funded account:
- Trailing max drawdown from highest balance
- Daily loss limit
- Auto-flatten before market close
- Maximum contract count
"""

from dataclasses import dataclass, field
from datetime import datetime, time
from zoneinfo import ZoneInfo


@dataclass
class AccountState:
    """Tracks the current state of the trading account."""
    starting_balance: float
    current_balance: float
    highest_balance: float
    daily_pnl: float = 0.0
    daily_trade_count: int = 0
    open_positions: int = 0
    current_date: str = ""

    def update_balance(self, pnl: float):
        self.current_balance += pnl
        self.daily_pnl += pnl
        if self.current_balance > self.highest_balance:
            self.highest_balance = self.current_balance

    def new_day(self, date_str: str):
        self.daily_pnl = 0.0
        self.daily_trade_count = 0
        self.current_date = date_str


@dataclass
class RuleCheckResult:
    allowed: bool
    reason: str
    details: dict = field(default_factory=dict)


class PropFirmRules:
    """Enforces Apex 50k funded account guardrails."""

    def __init__(self, config: dict):
        prop = config.get("prop_firm", {})
        account = config.get("account", {})

        self.trailing_max_drawdown = prop.get("trailing_max_drawdown", 2500)
        self.daily_loss_limit = prop.get("daily_loss_limit", 1250)
        self.max_contracts = prop.get("max_contracts", 5)
        self.auto_flatten_time = prop.get("auto_flatten_time", "15:55")
        self.auto_flatten_tz = ZoneInfo(prop.get("auto_flatten_timezone", "US/Eastern"))
        self.starting_balance = account.get("starting_balance", 50000)

    def create_account_state(self) -> AccountState:
        return AccountState(
            starting_balance=self.starting_balance,
            current_balance=self.starting_balance,
            highest_balance=self.starting_balance,
        )

    def can_trade(self, state: AccountState) -> RuleCheckResult:
        """Check all rules before opening a new trade."""
        # Check trailing max drawdown
        drawdown = state.highest_balance - state.current_balance
        if drawdown >= self.trailing_max_drawdown:
            return RuleCheckResult(
                allowed=False,
                reason="Trailing max drawdown limit reached",
                details={
                    "highest_balance": state.highest_balance,
                    "current_balance": state.current_balance,
                    "drawdown": drawdown,
                    "limit": self.trailing_max_drawdown,
                },
            )

        # Check daily loss limit
        if abs(state.daily_pnl) >= self.daily_loss_limit and state.daily_pnl < 0:
            return RuleCheckResult(
                allowed=False,
                reason="Daily loss limit reached",
                details={
                    "daily_pnl": state.daily_pnl,
                    "limit": self.daily_loss_limit,
                },
            )

        # Check remaining drawdown room
        remaining_drawdown = self.trailing_max_drawdown - drawdown
        remaining_daily = self.daily_loss_limit - abs(min(state.daily_pnl, 0))

        return RuleCheckResult(
            allowed=True,
            reason="All checks passed",
            details={
                "remaining_drawdown": remaining_drawdown,
                "remaining_daily_loss": remaining_daily,
                "drawdown": drawdown,
            },
        )

    def check_contracts(self, requested: int, current_open: int = 0) -> RuleCheckResult:
        """Check if the requested contract count is within limits."""
        total = requested + current_open
        if total > self.max_contracts:
            return RuleCheckResult(
                allowed=False,
                reason=f"Would exceed max contracts ({total} > {self.max_contracts})",
                details={"requested": requested, "current_open": current_open, "max": self.max_contracts},
            )
        return RuleCheckResult(allowed=True, reason="Within contract limits")

    def should_flatten(self, timestamp: datetime) -> bool:
        """Check if we should close all positions (approaching market close)."""
        if not self.auto_flatten_time:
            return False

        if timestamp.tzinfo is None:
            local = timestamp.replace(tzinfo=self.auto_flatten_tz)
        else:
            local = timestamp.astimezone(self.auto_flatten_tz)

        flatten_time = time.fromisoformat(self.auto_flatten_time)
        return local.time() >= flatten_time

    def max_risk_allowed(self, state: AccountState) -> float:
        """Calculate the maximum dollar risk allowed for the next trade."""
        drawdown_room = self.trailing_max_drawdown - (state.highest_balance - state.current_balance)
        daily_room = self.daily_loss_limit - abs(min(state.daily_pnl, 0))
        return max(0, min(drawdown_room, daily_room))
