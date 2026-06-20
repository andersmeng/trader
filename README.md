# trader

An extensible Python framework for algorithmic trading with backtesting, paper trading, and ML-based pattern recognition.

## Architecture

```
trader/
├── main.py                   CLI entry point
├── trader/
│   ├── core/                 Data models
│   │   ├── bar.py            OHLCV bar
│   │   ├── order.py          Order, OrderSide, OrderType, OrderStatus
│   │   └── portfolio.py      Portfolio, Position, TradeRecord, equity curve
│   ├── engine/               Trading engines
│   │   ├── base.py           Abstract engine with event hooks
│   │   ├── backtest.py       Historical backtesting
│   │   └── paper.py          Real-time paper trading with simulated delays
│   ├── strategy/             Strategy interface
│   │   └── base.py           Abstract Strategy class
│   ├── data/                 Data sources
│   │   ├── source.py         DataSource, CSVDataSource, RandomWalkDataSource
│   │   └── pattern_generator.py  Synthetic data with injected IHS/cup patterns
│   ├── ml/                   Machine learning pipeline
│   │   ├── features.py       Feature extraction (returns, ratios, RSI, volatility)
│   │   ├── labeler.py        Pattern labeling (inverse H&S, cup breakout)
│   │   ├── model.py          sklearn MLPClassifier wrapper
│   │   └── trainer.py        Dataset builder + training loop
│   ├── metrics/              Performance analysis
│   │   └── performance.py    Sharpe, drawdown, win rate, return report
│   └── examples/             Example strategies
│       ├── sma_cross.py      SMA crossover, mean reversion, buy & hold
│       ├── ml_strategy.py    ML-based strategy with TP/SL
│       ├── run_backtest.py   Backtest runner
│       ├── run_paper.py      Paper trade runner
│       └── run_ml.py         ML training + backtest comparison
```

## Quick Start

```bash
python main.py backtest      # SMA crossover on random walk data
python main.py paper         # Paper trade with simulated real-time
python main.py compare       # Compare multiple strategies
python main.py ml            # Train ML model + backtest comparison
python main.py csv data.csv  # Backtest on your CSV data
```

## Writing a Strategy

Create a strategy by subclassing `Strategy` and implementing `handle_bar`:

```python
from trader.strategy.base import Strategy


class MyStrategy(Strategy):
    def __init__(self):
        super().__init__()
        self._prev_close = None

    def handle_bar(self, bar):
        if self._prev_close and bar.close > self._prev_close * 1.01:
            return self.buy(bar.symbol, 100)
        if self._prev_close and bar.close < self._prev_close * 0.99:
            qty = self.get_position(bar.symbol)
            if qty:
                return self.sell(bar.symbol, qty)
        self._prev_close = bar.close
```

Return `self.buy()` or `self.sell()` to generate orders. Return `None` to skip. Return a list for multiple orders.

## Running a Backtest

```python
from trader.data.source import CSVDataSource
from trader.engine.backtest import BacktestEngine
from trader.examples.sma_cross import SMACrossover

data = CSVDataSource("data/AAPL.csv", symbol="AAPL")
strategy = SMACrossover(fast_period=10, slow_period=30)
engine = BacktestEngine(data, strategy, initial_capital=100_000.0)
engine.run(progress=True)
engine.report()
```

## Paper Trading

```python
from datetime import timedelta
from trader.data.source import RandomWalkDataSource
from trader.engine.paper import PaperTradeEngine
from trader.examples.sma_cross import SMACrossover

data = RandomWalkDataSource(symbol="ACME",
    interval=timedelta(seconds=5),  # 5-second bars
    bar_count=500, volatility=0.015)
strategy = SMACrossover(fast_period=5, slow_period=15)
engine = PaperTradeEngine(data, strategy, speed_multiplier=10.0)

def on_bar(bar):
    eq = engine.portfolio.total_equity
    print(f"{bar.symbol} ${bar.close:.2f} equity=${eq:.2f}")

engine.on_bar_event(on_bar)
engine.run(max_bars=100)
```

## ML Pattern Recognition

The ML pipeline trains a neural network to detect chart patterns:

| Step | Description |
|---|---|
| **Feature extraction** | 13 features: price returns (1/3/5/10/20-bar), SMA ratios, volatility, volume ratio, RSI, position in range |
| **Pattern labeling** | Detects inverse head & shoulders and cup breakout via geometric analysis |
| **Model** | sklearn `MLPClassifier` with two hidden layers (64, 32) |
| **Training data** | `PatternInjectedDataSource` generates synthetic data with embedded patterns |

```bash
python main.py ml
```

This trains a model on synthetic pattern data and compares performance against:
- In-distribution data (same pattern type) — tests memorization
- Out-of-distribution data (plain random walk) — tests generalization

### Features (13 total)

`ret_1`, `ret_3`, `ret_5`, `ret_10`, `ret_20` — price returns over N bars  
`price_to_sma5`, `sma5_to_sma10`, `sma10_to_sma20` — SMA ratios  
`volatility` — 10-bar rolling std of returns  
`vol_ratio` — current volume / 20-bar average  
`position_in_range` — where close sits in 10-bar range  
`rsi` — 14-bar RSI normalized to [0,1]  
`norm_pos` — normalized position in full window

### Strategies

Two ML strategies are provided:

**MLPatternStrategy** — uses fixed percentage take-profit (6%) and stop-loss (3%). Enters at market when the model detects a pattern above the confidence threshold.

**MLBreakoutStrategy** — uses geometric levels derived from the pattern shape:

| Pattern | Entry | Stop Loss | Take Profit |
|---|---|---|---|
| Inverse H&S | Neckline × 1.002 | Head trough × 0.98 | Neckline + pattern height |
| Cup Breakout | Rim × 1.002 | Cup trough × 0.98 | Rim + cup depth |

The strategy prints each trade's levels and risk:reward ratio:
```
>>> cup_breakout entry=$91.55 sl=$83.15 tp=$97.89 rr=0.75
>>> inverse_head_shoulders entry=$97.75 sl=$83.15 tp=$110.26 rr=0.86
```

`get_pattern_levels(prices, lookback)` is exported from `trader.ml.labeler` — you can call it on any price array to get entry/SL/TP from the most recent window.

## Data Sources

| Source | Description |
|---|---|
| `CSVDataSource(path, symbol)` | Load OHLCV from CSV (columns: timestamp, open, high, low, close, volume) |
| `RandomWalkDataSource(...)` | Synthetic geometric Brownian motion |
| `PatternInjectedDataSource(...)` | Random walk with embedded IHS and cup breakout patterns |
| `MultiSymbolDataSource(sources)` | Combine multiple sources |

## Order Types

| Type | Behavior |
|---|---|
| `MARKET` | Fills at bar close |
| `LIMIT` | Fills if price crosses limit |
| `STOP` | Fills if price crosses stop |

## Performance Metrics

Generated by `engine.report()`:

- Total return ($ and %)
- Sharpe ratio (annualized, 252-day)
- Maximum drawdown ($ and %)
- Total trades, win rate, win/loss counts
- Full equity curve (timestamps)

## Dependencies

- **Required**: Python 3.10+ (stdlib only)
- **Optional**: scikit-learn (for ML pipeline)

```
pip install scikit-learn
```
