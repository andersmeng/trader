from ..data.source import RandomWalkDataSource
from ..data.pattern_generator import PatternInjectedDataSource
from ..engine.backtest import BacktestEngine
from ..ml.features import FeatureExtractor
from ..ml.labeler import PatternLabeler
from ..ml.model import TradingModel
from ..ml.trainer import Trainer
from .ml_strategy import MLPatternStrategy
from .ml_breakout_strategy import MLBreakoutStrategy


def _run_backtest(data_source, model_path: str, label: str,
                  strategy_class=MLPatternStrategy, **kwargs):
    strategy = strategy_class(
        model_path=model_path,
        confidence_threshold=kwargs.get("threshold", 0.20),
        lookback=60,
    )

    engine = BacktestEngine(
        data_source=data_source,
        strategy=strategy,
        initial_capital=100_000.0,
    )

    engine.run(progress=False)
    eq = engine.portfolio.total_equity
    ret = (eq - 100_000) / 100_000 * 100
    trades = len(engine.portfolio.trades)
    print(f"  {label:45s}  Final: ${eq:>9,.2f}  Return: {ret:>7.2f}%  Trades: {trades}")
    return engine


def train_and_backtest():
    print("ML Pattern Recognition: Train + Backtest")
    print("=" * 55)

    print("\n[1/3] Generating training data (with injected patterns)...")
    train_data = PatternInjectedDataSource(
        symbol="TRAIN", bar_count=4000,
        pattern_density=0.15, volatility=0.012,
    )

    print("[2/3] Training neural network...")
    trainer = Trainer()
    result = trainer.train(train_data)

    if result["status"] == "no_data":
        train_data = PatternInjectedDataSource(
            symbol="TRAIN", bar_count=6000,
            pattern_density=0.20, volatility=0.015,
        )
        result = trainer.train(train_data)

    print(f"  Training samples: {result['samples']}")
    print(f"  Model accuracy:   {result['accuracy']:.2%}")
    names = PatternLabeler.label_names()
    dist = result['class_distribution']
    for i, c in enumerate(dist):
        name = names[i] if i < len(names) else f"class_{i}"
        print(f"    {name}: {c}")

    model_path = "/tmp/trader_model.pkl"
    trainer.model.save(model_path)

    print("\n[3/3] Backtesting comparison:")
    print("-" * 60)

    fe = FeatureExtractor()
    print(f"  Model features ({fe.n_features}): {', '.join(fe.feature_names())}")
    print()

    print("Fixed TP/SL strategy (MLPatternStrategy):")
    test1 = PatternInjectedDataSource(
        symbol="PTRN", bar_count=2000,
        pattern_density=0.12, volatility=0.012,
    )
    _run_backtest(test1, model_path, "  Pattern data (in-dist)")

    test2 = RandomWalkDataSource(
        symbol="RAND", bar_count=2000, volatility=0.015,
    )
    _run_backtest(test2, model_path, "  Random walk (ood)")

    print()
    print("Geometric levels strategy (MLBreakoutStrategy):")
    test3 = PatternInjectedDataSource(
        symbol="PTRN", bar_count=2000,
        pattern_density=0.12, volatility=0.012,
    )
    _run_backtest(test3, model_path, "  Pattern data (in-dist)",
                  strategy_class=MLBreakoutStrategy, threshold=0.30)

    test4 = RandomWalkDataSource(
        symbol="RAND", bar_count=2000, volatility=0.015,
    )
    _run_backtest(test4, model_path, "  Random walk (ood)",
                  strategy_class=MLBreakoutStrategy, threshold=0.30)

    return trainer


if __name__ == "__main__":
    train_and_backtest()
