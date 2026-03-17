"""Tests for position sizing and prop firm rules."""

import pytest

from src.risk.position_sizer import PositionSizer
from src.risk.prop_firm_rules import PropFirmRules, AccountState


def _default_configs():
    strategy = {
        "instruments": {
            "MNQ": {"tick_size": 0.25, "tick_value": 0.50, "point_value": 2.0, "exchange": "CME"},
            "MES": {"tick_size": 0.25, "tick_value": 1.25, "point_value": 5.0, "exchange": "CME"},
        }
    }
    risk = {
        "account": {"starting_balance": 50000},
        "risk": {"max_risk_per_trade": 100, "max_contracts": 2, "max_concurrent_positions": 1},
        "prop_firm": {
            "trailing_max_drawdown": 2500,
            "daily_loss_limit": 1250,
            "max_contracts": 5,
            "auto_flatten_time": "15:55",
            "auto_flatten_timezone": "US/Eastern",
        },
        "costs": {"commission_per_contract": 3.50, "slippage_ticks": 1},
    }
    return strategy, risk


class TestPositionSizer:
    def test_basic_mnq_sizing(self):
        """MNQ: $2/point. 20pt SL = $40 risk/contract. $100 budget = 2 contracts."""
        strategy, risk = _default_configs()
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("MNQ", entry_price=21000, stop_loss=20980)
        # 20pt SL * $2/pt = $40 risk per contract
        # $100 / $40 = 2.5 → 2 contracts
        assert pos.contracts == 2
        assert pos.risk_per_contract == 40.0
        assert pos.total_risk == 80.0

    def test_basic_mes_sizing(self):
        """MES: $5/point. 10pt SL = $50 risk/contract. $100 budget = 2 contracts."""
        strategy, risk = _default_configs()
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("MES", entry_price=5500, stop_loss=5490)
        assert pos.contracts == 2
        assert pos.risk_per_contract == 50.0
        assert pos.total_risk == 100.0

    def test_capped_by_personal_max(self):
        """Personal max_contracts (2) caps even if risk allows more."""
        strategy, risk = _default_configs()
        risk["risk"]["max_risk_per_trade"] = 500  # Could afford many contracts
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("MNQ", entry_price=21000, stop_loss=20990)
        # 10pt SL * $2 = $20/contract. $500/$20 = 25 → capped at 2
        assert pos.contracts == 2

    def test_minimum_one_contract(self):
        """Even if risk exceeds budget, trades minimum 1 contract with warning."""
        strategy, risk = _default_configs()
        risk["risk"]["max_risk_per_trade"] = 10  # Very tight budget
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("MNQ", entry_price=21000, stop_loss=20950)
        # 50pt SL * $2 = $100/contract > $10 budget
        assert pos.contracts == 1
        assert "minimum 1 contract" in pos.reason

    def test_zero_sl_distance(self):
        """Zero SL distance returns 0 contracts."""
        strategy, risk = _default_configs()
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("MNQ", entry_price=21000, stop_loss=21000)
        assert pos.contracts == 0

    def test_unknown_instrument(self):
        """Unknown instrument returns 0 contracts."""
        strategy, risk = _default_configs()
        sizer = PositionSizer(risk, strategy)

        pos = sizer.calculate("UNKNOWN", entry_price=100, stop_loss=90)
        assert pos.contracts == 0


class TestPropFirmRules:
    def test_can_trade_normal(self):
        """Normal conditions allow trading."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)
        state = rules.create_account_state()

        result = rules.can_trade(state)
        assert result.allowed is True

    def test_trailing_drawdown_blocks(self):
        """Trading blocked when trailing drawdown limit reached."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)
        state = rules.create_account_state()

        # Simulate a peak and then loss
        state.highest_balance = 52000  # Peak
        state.current_balance = 49500  # $2500 drawdown exactly
        result = rules.can_trade(state)
        assert result.allowed is False
        assert "drawdown" in result.reason.lower()

    def test_daily_loss_blocks(self):
        """Trading blocked when daily loss limit reached."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)
        state = rules.create_account_state()

        state.daily_pnl = -1250  # Hit daily limit
        result = rules.can_trade(state)
        assert result.allowed is False
        assert "daily" in result.reason.lower()

    def test_contract_limit(self):
        """Exceeding max contracts is rejected."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)

        result = rules.check_contracts(requested=6, current_open=0)
        assert result.allowed is False

        result = rules.check_contracts(requested=3, current_open=3)
        assert result.allowed is False

        result = rules.check_contracts(requested=2, current_open=2)
        assert result.allowed is True

    def test_max_risk_allowed(self):
        """Max risk accounts for both drawdown and daily limits."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)
        state = rules.create_account_state()

        # Fresh account: full drawdown room
        max_risk = rules.max_risk_allowed(state)
        assert max_risk == 1250  # min(2500 drawdown, 1250 daily) = 1250

        # After some losses
        state.daily_pnl = -500
        state.current_balance = 49500
        state.highest_balance = 50000
        max_risk = rules.max_risk_allowed(state)
        assert max_risk == 750  # min(2500-500, 1250-500) = min(2000, 750) = 750

    def test_new_day_resets_daily_pnl(self):
        """New day resets daily P&L and trade count."""
        _, risk = _default_configs()
        rules = PropFirmRules(risk)
        state = rules.create_account_state()

        state.daily_pnl = -500
        state.daily_trade_count = 3
        state.new_day("2026-03-04")

        assert state.daily_pnl == 0.0
        assert state.daily_trade_count == 0
