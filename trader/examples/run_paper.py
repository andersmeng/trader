from datetime import timedelta

from ..data.source import RandomWalkDataSource
from ..engine.paper import PaperTradeEngine
from ..strategy.base import Strategy
from .sma_cross import SMACrossover


def run_paper_example():
    print("Paper Trade Example: SMA Crossover Live Simulation")
    print("-" * 50)

    data = RandomWalkDataSource(
        symbol="ACME",
        start_price=100.0,
        bar_count=500,
        volatility=0.015,
        interval=timedelta(seconds=5),
    )

    strategy = SMACrossover(fast_period=5, slow_period=15)

    engine = PaperTradeEngine(
        data_source=data,
        strategy=strategy,
        initial_capital=100_000.0,
        speed_multiplier=10.0,
    )

    def print_status(bar):
        eq = engine.portfolio.total_equity
        pnl = eq - engine.portfolio.initial_capital
        print(f"  [{bar.timestamp.time():%H:%M:%S}] {bar.symbol}: "
              f"${bar.close:.2f} | Equity: ${eq:,.2f} | PnL: ${pnl:+,.2f}")

    engine.on_bar_event(print_status)

    engine.run(max_bars=50)

    print("\nFinal Report:")
    engine.report()

    return engine


if __name__ == "__main__":
    run_paper_example()
