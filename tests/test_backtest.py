"""Tests for the backtesting engine."""

import pandas as pd
import numpy as np
import pytest

from src.backtest.engine import BacktestEngine, TradeStatus
from src.backtest.metrics import compute_metrics
from src.strategy.signals import SignalDirection
from tests.scenario_builder import ScenarioBuilder


def _make_trending_data(direction: str = "up", candles: int = 50, start_price: float = 21000) -> pd.DataFrame:
    """Generate synthetic trending OHLCV data with FVG-friendly patterns."""
    dates = pd.date_range("2026-01-02 09:30", periods=candles, freq="5min")
    data = []

    price = start_price
    for i in range(candles):
        if direction == "up":
            move = np.random.uniform(1, 8)
            # Every 5 bars, make a bigger move to create FVG potential
            if i % 5 == 2:
                move = np.random.uniform(10, 20)

            o = price
            c = price + move
            h = max(o, c) + np.random.uniform(0, 3)
            l = min(o, c) - np.random.uniform(0, 2)
            price = c
        else:
            move = np.random.uniform(1, 8)
            if i % 5 == 2:
                move = np.random.uniform(10, 20)

            o = price
            c = price - move
            h = max(o, c) + np.random.uniform(0, 2)
            l = min(o, c) - np.random.uniform(0, 3)
            price = c

        data.append({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 1000})

    df = pd.DataFrame(data, index=dates)
    return df


def _default_configs():
    strategy = {
        "fvg": {"min_gap_size": {"MNQ": 3.0, "MES": 1.0}, "track_fills": True},
        "entry": {"retest_level": "edge", "order_type": "limit"},
        "exit": {"risk_reward_ratio": 2.0, "sl_mode": "beyond_fvg", "sl_buffer": {"MNQ": 5.0, "MES": 5.0}},
        "timeframe": {"primary": "5m", "higher_tf": None},
        "session": {"active_sessions": None},  # No session filter for tests
        "filters": {"max_trades_per_day": 10, "min_volume": 0, "require_htf_bias": False},
        "instruments": {
            "MNQ": {"tick_size": 0.25, "tick_value": 0.50, "point_value": 2.0, "exchange": "CME"},
            "MES": {"tick_size": 0.25, "tick_value": 1.25, "point_value": 5.0, "exchange": "CME"},
        },
    }
    risk = {
        "account": {"starting_balance": 50000},
        "risk": {"max_risk_per_trade": 200, "max_contracts": 2, "max_concurrent_positions": 1},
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


class TestBacktestEngine:
    def test_runs_without_error(self):
        """Engine runs on synthetic data without crashing."""
        strategy, risk = _default_configs()
        engine = BacktestEngine(strategy, risk)
        data = _make_trending_data("up", candles=100)

        result = engine.run(data, instrument="MNQ")

        assert result.starting_balance == 50000
        assert len(result.equity_curve) > 0
        assert result.data_start == data.index[0]
        assert result.data_end == data.index[-1]

    def test_trades_have_valid_fields(self):
        """All closed trades have required fields populated."""
        strategy, risk = _default_configs()
        engine = BacktestEngine(strategy, risk)
        data = _make_trending_data("up", candles=100)

        result = engine.run(data, instrument="MNQ")

        for trade in result.trades:
            assert trade.entry_price > 0
            assert trade.exit_price is not None
            assert trade.contracts >= 1
            assert trade.status != TradeStatus.OPEN
            assert trade.instrument == "MNQ"

    def test_equity_curve_length(self):
        """Equity curve has one entry per bar plus the initial balance."""
        strategy, risk = _default_configs()
        engine = BacktestEngine(strategy, risk)
        data = _make_trending_data("up", candles=50)

        result = engine.run(data, instrument="MNQ")

        # +1 for initial balance entry
        assert len(result.equity_curve) == len(data) + 1

    def test_commissions_deducted(self):
        """Trades include commission costs."""
        strategy, risk = _default_configs()
        engine = BacktestEngine(strategy, risk)
        data = _make_trending_data("up", candles=100)

        result = engine.run(data, instrument="MNQ")

        for trade in result.trades:
            assert trade.commission > 0
            # net_pnl should be pnl minus commission
            assert abs(trade.net_pnl - (trade.pnl - trade.commission)) < 0.01


class TestMetrics:
    def test_empty_result_metrics(self):
        """Metrics handle zero trades gracefully."""
        from src.backtest.engine import BacktestResult
        result = BacktestResult(
            trades=[],
            equity_curve=[50000],
            equity_timestamps=[pd.Timestamp("2026-01-01")],
            starting_balance=50000,
            ending_balance=50000,
            instrument="MNQ",
            timeframe="5m",
            data_start=pd.Timestamp("2026-01-01"),
            data_end=pd.Timestamp("2026-01-02"),
        )
        metrics = compute_metrics(result)

        assert metrics["total_trades"] == 0
        assert metrics["win_rate"] == 0
        assert metrics["net_pnl"] == 0

    def test_metrics_computed(self):
        """Metrics are computed from trades."""
        strategy, risk = _default_configs()
        engine = BacktestEngine(strategy, risk)
        data = _make_trending_data("up", candles=100)

        result = engine.run(data, instrument="MNQ")
        metrics = compute_metrics(result)

        assert "total_trades" in metrics
        assert "win_rate" in metrics
        assert "profit_factor" in metrics
        assert "max_drawdown" in metrics
        assert "sharpe_ratio" in metrics
        assert metrics["instrument"] == "MNQ"


class TestSubBarExecution:
    """Tests for 1m sub-bar execution resolution."""

    def _sub_bar_configs(self):
        """Configs with sub-bar execution enabled."""
        strategy = {
            "fvg": {"min_gap_size": {"MNQ": 3.0, "MES": 1.0}, "track_fills": True},
            "entry": {"retest_level": "edge", "order_type": "limit"},
            "exit": {"risk_reward_ratio": 2.0, "sl_mode": "beyond_fvg", "sl_buffer": {"MNQ": 5.0, "MES": 5.0}},
            "timeframe": {"primary": "5m", "execution": "1m", "higher_tf": None},
            "session": {"active_sessions": None},
            "filters": {"max_trades_per_day": 10, "min_volume": 0, "require_htf_bias": False},
            "instruments": {
                "MNQ": {"tick_size": 0.25, "tick_value": 0.50, "point_value": 2.0, "exchange": "CME"},
            },
        }
        risk = {
            "account": {"starting_balance": 50000},
            "risk": {"max_risk_per_trade": 200, "max_contracts": 2, "max_concurrent_positions": 1},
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

    def test_sub_bar_entry_timestamp(self):
        """Entry time should be 1m-aligned when using sub-bar execution."""
        builder = ScenarioBuilder(start_price=21000, timeframe="1min")
        data = (
            builder
            .trend_up(20, magnitude=3)
            .form_bullish_fvg(gap_size=5)
            .trend_up(10, magnitude=2)
            .chop(5, range_size=1)
        )

        fvg = builder.fvgs[0]
        # Wick into FVG zone
        data = data.wick_to(fvg.top - 0.5)

        # Calculate TP and drive there
        sl = fvg.bottom - 5.0
        sl_distance = fvg.top - sl
        tp = fvg.top + sl_distance * 2.0
        data = data.move_to(tp + 5, bars=40)

        data_1m = data.build_1m()

        strategy, risk = self._sub_bar_configs()
        engine = BacktestEngine(strategy, risk)
        result = engine.run(pd.DataFrame(), instrument="MNQ", data_1m=data_1m)

        if len(result.trades) >= 1:
            trade = result.trades[0]
            # Entry time should be on a 1m boundary, not necessarily 5m
            assert trade.entry_time.second == 0

    def test_sub_bar_sl_before_tp(self):
        """When SL hits before TP on 1m bars, trade closes at SL."""
        builder = ScenarioBuilder(start_price=21000, timeframe="1min")
        data = (
            builder
            .trend_up(20, magnitude=3)
            .form_bullish_fvg(gap_size=5)
            .trend_up(10, magnitude=2)
            .chop(5, range_size=1)
        )

        fvg = builder.fvgs[0]
        sl = fvg.bottom - 5.0

        # Wick into FVG zone to trigger entry
        data = data.wick_to(fvg.top - 0.5)

        # Drive price down through SL
        data = data.move_to(sl - 10, bars=15)

        data_1m = data.build_1m()

        strategy, risk = self._sub_bar_configs()
        engine = BacktestEngine(strategy, risk)
        result = engine.run(pd.DataFrame(), instrument="MNQ", data_1m=data_1m)

        sl_trades = [t for t in result.trades if t.status == TradeStatus.CLOSED_SL]
        if len(result.trades) >= 1:
            assert len(sl_trades) >= 1

    def test_sub_bar_tp_before_sl(self):
        """When TP hits before SL on 1m bars, trade closes at TP."""
        builder = ScenarioBuilder(start_price=21000, timeframe="1min")
        data = (
            builder
            .trend_up(20, magnitude=3)
            .form_bullish_fvg(gap_size=5)
            .trend_up(10, magnitude=2)
            .chop(5, range_size=1)
        )

        fvg = builder.fvgs[0]

        # Wick into FVG zone to trigger entry
        data = data.wick_to(fvg.top - 0.5)

        # Drive price well above any possible TP to ensure at least one TP hit.
        # The 1m→5m aggregation may create additional FVGs with higher entries,
        # so we overshoot significantly.
        data = data.move_to(builder.current_price + 80, bars=50)

        data_1m = data.build_1m()

        strategy, risk = self._sub_bar_configs()
        engine = BacktestEngine(strategy, risk)
        result = engine.run(pd.DataFrame(), instrument="MNQ", data_1m=data_1m)

        tp_trades = [t for t in result.trades if t.status == TradeStatus.CLOSED_TP]
        if len(result.trades) >= 1:
            assert len(tp_trades) >= 1

    def test_sub_bar_entry_then_exit_same_window(self):
        """Entry + SL exit within the same 5m bar window."""
        builder = ScenarioBuilder(start_price=21000, timeframe="1min")
        data = (
            builder
            .trend_up(20, magnitude=3)
            .form_bullish_fvg(gap_size=5)
            .trend_up(10, magnitude=2)
            .chop(5, range_size=1)
        )

        fvg = builder.fvgs[0]
        sl = fvg.bottom - 5.0

        # Wick into FVG zone then immediately crash through SL
        data = data.wick_to(fvg.top - 0.5)
        data = data.move_to(sl - 20, bars=2)

        # Add more bars so we have enough data
        data = data.flat(20)

        data_1m = data.build_1m()

        strategy, risk = self._sub_bar_configs()
        engine = BacktestEngine(strategy, risk)
        result = engine.run(pd.DataFrame(), instrument="MNQ", data_1m=data_1m)

        # If a trade was entered, it should be closed
        for trade in result.trades:
            assert trade.status != TradeStatus.OPEN

    def test_no_1m_data_still_runs(self):
        """data_1m=None runs the Blastoise pipeline on 5m bars without error."""
        builder = ScenarioBuilder(start_price=21000)
        data = (
            builder
            .trend_up(4, magnitude=3)
            .form_bullish_fvg(gap_size=5)
            .trend_up(2, magnitude=2)
            .chop(1, range_size=1)
        )

        fvg = builder.fvgs[0]
        data = data.wick_to(fvg.top - 0.5)
        sl = fvg.bottom - 5.0
        sl_distance = fvg.top - sl
        tp = fvg.top + sl_distance * 2.0
        data = data.move_to(tp + 5, bars=8)

        result_data = data.build()

        strategy, risk = self._sub_bar_configs()
        engine = BacktestEngine(strategy, risk)
        result = engine.run(result_data, instrument="MNQ", data_1m=None)

        # Should complete without error and return a valid result
        assert result is not None
        assert isinstance(result.equity_curve, list)
        assert result.starting_balance == 50000
