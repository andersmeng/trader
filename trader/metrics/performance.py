from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
import math

from ..core.portfolio import Portfolio


@dataclass
class PerformanceReport:
    initial_capital: float = 0.0
    final_equity: float = 0.0
    total_return: float = 0.0
    total_return_pct: float = 0.0
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    win_rate: float = 0.0
    max_drawdown: float = 0.0
    max_drawdown_pct: float = 0.0
    sharpe_ratio: float = 0.0
    total_fees: float = 0.0


def compute_returns(equity_curve: list[tuple[datetime, float]]) -> list[float]:
    if len(equity_curve) < 2:
        return []
    returns = []
    for i in range(1, len(equity_curve)):
        prev = equity_curve[i - 1][1]
        curr = equity_curve[i][1]
        if prev != 0:
            returns.append((curr - prev) / prev)
        else:
            returns.append(0.0)
    return returns


def compute_max_drawdown(equity_curve: list[tuple[datetime, float]]) -> tuple[float, float]:
    if not equity_curve:
        return 0.0, 0.0
    peak = equity_curve[0][1]
    max_dd = 0.0
    max_dd_pct = 0.0
    for _, eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = peak - eq
        dd_pct = dd / peak if peak > 0 else 0
        if dd > max_dd:
            max_dd = dd
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
    return max_dd, max_dd_pct * 100


def compute_sharpe(returns: list[float], risk_free_rate: float = 0.0,
                   periods_per_year: int = 252) -> float:
    if len(returns) < 2:
        return 0.0
    mean_ret = sum(returns) / len(returns)
    variance = sum((r - mean_ret) ** 2 for r in returns) / (len(returns) - 1)
    if variance <= 0:
        return 0.0
    std = math.sqrt(variance)
    if std == 0:
        return 0.0
    annual_ret = (1 + mean_ret) ** periods_per_year - 1
    annual_std = std * math.sqrt(periods_per_year)
    return (annual_ret - risk_free_rate) / annual_std if annual_std > 0 else 0.0


def analyze(portfolio: Portfolio) -> PerformanceReport:
    report = PerformanceReport()
    report.initial_capital = portfolio.initial_capital
    report.final_equity = portfolio.total_equity
    report.total_return = report.final_equity - report.initial_capital
    report.total_return_pct = (report.total_return / report.initial_capital) * 100
    report.total_trades = len(portfolio.trades)
    report.total_fees = portfolio.total_fees

    for t in portfolio.trades:
        if t.side.name == "SELL":
            if t.pnl > 0:
                report.winning_trades += 1
            elif t.pnl < 0:
                report.losing_trades += 1

    total_closed = report.winning_trades + report.losing_trades
    report.win_rate = (report.winning_trades / total_closed * 100) if total_closed > 0 else 0.0

    dd, dd_pct = compute_max_drawdown(portfolio.equity_curve)
    report.max_drawdown = dd
    report.max_drawdown_pct = dd_pct

    returns = compute_returns(portfolio.equity_curve)
    report.sharpe_ratio = compute_sharpe(returns)

    return report


def print_report(report: PerformanceReport):
    print("=" * 50)
    print("PERFORMANCE REPORT")
    print("=" * 50)
    print(f"  Initial Capital:    ${report.initial_capital:>10,.2f}")
    print(f"  Final Equity:       ${report.final_equity:>10,.2f}")
    print(f"  Total Return:       ${report.total_return:>10,.2f}")
    print(f"  Total Return %:     {report.total_return_pct:>10.2f}%")
    print(f"  Sharpe Ratio:       {report.sharpe_ratio:>10.4f}")
    print(f"  Max Drawdown:       ${report.max_drawdown:>10,.2f}")
    print(f"  Max Drawdown %:     {report.max_drawdown_pct:>10.2f}%")
    print(f"  Total Trades:       {report.total_trades:>10}")
    print(f"  Win Rate:           {report.win_rate:>10.2f}%")
    print(f"  Total Fees:         ${report.total_fees:>10,.2f}")
    print("=" * 50)
