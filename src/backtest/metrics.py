"""Performance analytics and reporting for backtest results.

Computes standard trading metrics: win rate, profit factor,
max drawdown, Sharpe ratio, and generates trade log CSV + equity curve.
"""

import re
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from src.backtest.engine import BacktestResult, PipelineStats, TradeStatus, SignalDirection


def compute_metrics(result: BacktestResult) -> dict:
    """Compute performance metrics from a backtest result."""
    trades = result.trades
    if not trades:
        return _empty_metrics(result)

    pnls = [t.net_pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_trades = len(trades)
    win_count = len(wins)
    loss_count = len(losses)
    win_rate = win_count / total_trades if total_trades > 0 else 0

    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    net_pnl = sum(pnls)
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    avg_rr = abs(avg_win / avg_loss) if avg_loss != 0 else float("inf")

    # Max drawdown from equity curve
    equity = np.array(result.equity_curve)
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0
    max_drawdown_pct = (max_drawdown / np.max(peak)) * 100 if np.max(peak) > 0 else 0

    # Sharpe ratio (annualized from daily PnL)
    if len(trades) > 1:
        daily_pnls = {}
        for t in trades:
            day = t.entry_time.date() if hasattr(t.entry_time, 'date') else str(t.entry_time)[:10]
            daily_pnls[day] = daily_pnls.get(day, 0) + t.net_pnl
        daily_vals = list(daily_pnls.values())
        sharpe = (np.mean(daily_vals) / np.std(daily_vals)) * np.sqrt(252) if np.std(daily_vals) > 0 else 0
    else:
        sharpe = 0

    # Trade duration
    durations = []
    for t in trades:
        if t.exit_time and t.entry_time:
            dur = (t.exit_time - t.entry_time).total_seconds() / 60  # minutes
            durations.append(dur)
    avg_duration = np.mean(durations) if durations else 0

    # Total commissions
    total_commission = sum(t.commission for t in trades)

    # Exit type breakdown
    tp_exits = sum(1 for t in trades if t.status == TradeStatus.CLOSED_TP)
    sl_exits = sum(1 for t in trades if t.status == TradeStatus.CLOSED_SL)
    flatten_exits = sum(1 for t in trades if t.status == TradeStatus.CLOSED_FLATTEN)

    return {
        "total_trades": total_trades,
        "win_count": win_count,
        "loss_count": loss_count,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "net_pnl": net_pnl,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_rr_ratio": avg_rr,
        "max_drawdown": max_drawdown,
        "max_drawdown_pct": max_drawdown_pct,
        "sharpe_ratio": sharpe,
        "avg_trade_duration_min": avg_duration,
        "total_commission": total_commission,
        "starting_balance": result.starting_balance,
        "ending_balance": result.ending_balance,
        "return_pct": ((result.ending_balance - result.starting_balance) / result.starting_balance) * 100,
        "tp_exits": tp_exits,
        "sl_exits": sl_exits,
        "flatten_exits": flatten_exits,
        "instrument": result.instrument,
        "timeframe": result.timeframe,
        "data_start": str(result.data_start),
        "data_end": str(result.data_end),
    }


def print_report(metrics: dict):
    """Print a formatted performance report to console."""
    print("\n" + "=" * 60)
    print("  BACKTEST PERFORMANCE REPORT")
    print("=" * 60)
    print(f"  Instrument:      {metrics['instrument']}")
    print(f"  Timeframe:       {metrics['timeframe']}")
    print(f"  Period:          {metrics['data_start']} → {metrics['data_end']}")
    print("-" * 60)
    print(f"  Total Trades:    {metrics['total_trades']}")
    print(f"  Win Rate:        {metrics['win_rate']:.1%}")
    print(f"  Profit Factor:   {metrics['profit_factor']:.2f}")
    print(f"  Avg Win:         ${metrics['avg_win']:.2f}")
    print(f"  Avg Loss:        ${metrics['avg_loss']:.2f}")
    print(f"  Avg R:R:         {metrics['avg_rr_ratio']:.2f}")
    print("-" * 60)
    print(f"  Net P&L:         ${metrics['net_pnl']:.2f}")
    print(f"  Return:          {metrics['return_pct']:.2f}%")
    print(f"  Max Drawdown:    ${metrics['max_drawdown']:.2f} ({metrics['max_drawdown_pct']:.1f}%)")
    print(f"  Sharpe Ratio:    {metrics['sharpe_ratio']:.2f}")
    print("-" * 60)
    print(f"  TP Exits:        {metrics['tp_exits']}")
    print(f"  SL Exits:        {metrics['sl_exits']}")
    print(f"  Flatten Exits:   {metrics['flatten_exits']}")
    print(f"  Commissions:     ${metrics['total_commission']:.2f}")
    print(f"  Avg Duration:    {metrics['avg_trade_duration_min']:.1f} min")
    print("-" * 60)
    print(f"  Starting Bal:    ${metrics['starting_balance']:,.2f}")
    print(f"  Ending Bal:      ${metrics['ending_balance']:,.2f}")
    print("=" * 60 + "\n")


def print_pipeline_funnel(result: BacktestResult):
    """Print Blastoise pipeline funnel stats (if available)."""
    stats = result.pipeline_stats
    if stats is None:
        return

    print("\n" + "=" * 60)
    print("  BLASTOISE PIPELINE FUNNEL")
    print("=" * 60)
    print(f"  Trading days:            {stats.trading_days}")
    print(f"  Days with DOL levels:    {stats.days_with_dol_levels}")
    print(f"  Days with trades:        {stats.days_with_trades}")
    print("-" * 60)
    print(f"  Sweeps detected:         {stats.sweep_detected}")
    print(f"  Sweeps timed out:        {stats.sweep_timed_out}")
    print(f"  Sweeps confirmed:        {stats.sweep_confirmed}")
    print(f"  Both-sides killed days:  {stats.both_sides_killed}")
    print("-" * 60)
    print(f"  MSS triggered:           {stats.mss_triggered}")
    print(f"  MSS auto from sweep:     {stats.mss_auto_from_sweep}")
    print(f"  MSS stale resets:        {stats.mss_stale_reset}")
    print("-" * 60)
    print(f"  FVGs detected (raw):     {stats.fvg_detected}")
    print(f"  FVGs passed filters:     {stats.fvg_passed_filters}")
    print(f"  FVGs killed by range:    {stats.fvg_filtered_by_candle_range}")
    print(f"  FVGs killed by ratio:    {stats.fvg_filtered_by_body_ratio}")
    print(f"  IFVGs detected:          {stats.ifvg_detected}")
    print("-" * 60)
    print(f"  IFVG filled same-bar:    {stats.ifvg_filled_same_bar}")
    print(f"  IFVG filled next-bar:    {stats.ifvg_filled_next_bar}")
    print(f"  IFVG market fallback:    {stats.ifvg_market_fallback}")
    print(f"  IFVG pending expired:    {stats.ifvg_pending_expired}")
    print("-" * 60)
    print(f"  FVG retests detected:    {stats.fvg_retest_detected}")
    print(f"  Retest filled same-bar:  {stats.fvg_retest_filled_same_bar}")
    print(f"  Retest filled next-bar:  {stats.fvg_retest_filled_next_bar}")
    print(f"  Retest pending expired:  {stats.fvg_retest_pending_expired}")
    print(f"  FVG retest entries:      {stats.fvg_retest_entries}")
    print("-" * 60)
    print(f"  Total entries:           {stats.entries}")
    print("-" * 60)
    if stats.entries_by_hour:
        print("  Entries by hour (ET):")
        for hour in sorted(stats.entries_by_hour.keys()):
            count = stats.entries_by_hour[hour]
            bar = "#" * count
            print(f"    {hour:02d}:00  {count:3d}  {bar}")
    print("=" * 60 + "\n")


def export_trade_log(result: BacktestResult, output_dir: str = "output") -> str:
    """Export trade log to CSV file."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    for t in result.trades:
        rows.append({
            "entry_time": t.entry_time,
            "exit_time": t.exit_time,
            "direction": t.direction.value,
            "instrument": t.instrument,
            "entry_price": t.entry_price,
            "exit_price": t.exit_price,
            "stop_loss": t.stop_loss,
            "take_profit": t.take_profit,
            "contracts": t.contracts,
            "status": t.status.value,
            "pnl": t.pnl,
            "commission": t.commission,
            "net_pnl": t.net_pnl,
            "entry_type": t.entry_type,
        })

    df = pd.DataFrame(rows)
    instrument_lower = result.instrument.lower()
    existing = list(Path(output_dir).glob(f"trades_{instrument_lower}_*.csv"))
    nums = [int(m.group(1)) for f in existing if (m := re.search(r'_(\d+)\.csv$', f.name))]
    next_num = max(nums, default=0) + 1
    filepath = f"{output_dir}/trades_{instrument_lower}_{next_num}.csv"
    df.to_csv(filepath, index=False)
    return filepath


def plot_equity_curve(result: BacktestResult, output_dir: str = "output") -> str:
    """Plot and save the equity curve."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(result.equity_timestamps, result.equity_curve, linewidth=1.5, color="#3B82F6")
    ax.fill_between(
        result.equity_timestamps, result.equity_curve,
        result.starting_balance, alpha=0.1, color="#3B82F6",
    )
    ax.axhline(y=result.starting_balance, color="gray", linestyle="--", alpha=0.5)
    ax.set_title(f"Equity Curve — {result.instrument} {result.timeframe}", fontsize=14)
    ax.set_ylabel("Account Balance ($)")
    ax.set_xlabel("Time")
    ax.grid(True, alpha=0.3)

    instrument_lower = result.instrument.lower()
    existing = list(Path(output_dir).glob(f"equity_{instrument_lower}_*.png"))
    nums = [int(m.group(1)) for f in existing if (m := re.search(r'_(\d+)\.png$', f.name))]
    next_num = max(nums, default=0) + 1
    filepath = f"{output_dir}/equity_{instrument_lower}_{next_num}.png"
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def _empty_metrics(result: BacktestResult) -> dict:
    return {
        "total_trades": 0, "win_count": 0, "loss_count": 0,
        "win_rate": 0, "profit_factor": 0, "net_pnl": 0,
        "gross_profit": 0, "gross_loss": 0, "avg_win": 0, "avg_loss": 0,
        "avg_rr_ratio": 0, "max_drawdown": 0, "max_drawdown_pct": 0,
        "sharpe_ratio": 0, "avg_trade_duration_min": 0, "total_commission": 0,
        "starting_balance": result.starting_balance,
        "ending_balance": result.ending_balance,
        "return_pct": 0, "tp_exits": 0, "sl_exits": 0, "flatten_exits": 0,
        "instrument": result.instrument, "timeframe": result.timeframe,
        "data_start": str(result.data_start), "data_end": str(result.data_end),
    }
