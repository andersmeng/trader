from ..data.source import RandomWalkDataSource
from ..data.source import CSVDataSource
from ..engine.backtest import BacktestEngine
from ..strategy.base import Strategy
from .sma_cross import SMACrossover, MeanReversion, BuyAndHold


def run_backtest_example():
    print("Backtest Example: SMA Crossover on Random Walk Data")
    print("-" * 50)

    data = RandomWalkDataSource(
        symbol="ACME",
        start_price=100.0,
        bar_count=2000,
        volatility=0.015,
        start_time=None,
    )

    strategy = SMACrossover(fast_period=10, slow_period=30)

    engine = BacktestEngine(
        data_source=data,
        strategy=strategy,
        initial_capital=100_000.0,
    )

    engine.run(progress=True)
    engine.report()

    return engine


def run_with_csv(filepath: str, symbol: str | None = None):
    data = CSVDataSource(filepath, symbol=symbol)
    strategy = SMACrossover(fast_period=10, slow_period=30)

    engine = BacktestEngine(
        data_source=data,
        strategy=strategy,
        initial_capital=100_000.0,
    )

    engine.run(progress=True)
    return engine.report()


if __name__ == "__main__":
    run_backtest_example()
