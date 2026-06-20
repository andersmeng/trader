from ..data.fetcher import fetch_bars, fetch_bars_parallel
from ..data.memory_source import MemoryDataSource
from ..data.pattern_generator import PatternInjectedDataSource
from ..engine.backtest import BacktestEngine
from ..ml.features import FeatureExtractor
from ..ml.labeler import PatternLabeler
from ..ml.trainer import Trainer
from ..ml.model import TradingModel
from ..ml.direction import DirectionModel
from ..ml.general_trainer import ensure_general_models
from .ml_strategy import MLPatternStrategy
from .ml_breakout_strategy import MLBreakoutStrategy
from .ml_direction_strategy import MLDirectionStrategy
from ..metrics.performance import analyze
from .sma_cross import SMACrossover, BuyAndHold


DEFAULT_SYMBOLS = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
                   "SPY", "QQQ", "XOM", "JPM", "INTC"]


def _train_pattern_model() -> str:
    synth = PatternInjectedDataSource(
        symbol="SYNTH", bar_count=4000, pattern_density=0.15, volatility=0.012)
    trainer = Trainer()
    trainer.train(synth)
    path = "/tmp/real_pat_model.pkl"
    trainer.model.save(path)
    return path


def _train_direction_model(bars: list) -> tuple[str, dict]:
    ds = MemoryDataSource(bars)
    model = DirectionModel()
    result = model.train(ds)
    path = "/tmp/per_stock_dir_model.pkl"
    model.save(path)
    return path, result


def _run_single(bars, pat_model: str, dir_model: str,
                general_dir_model: str, symbol: str,
                threshold: float, commission_pct: float = 0.001,
                slippage_pct: float = 0.0005) -> dict:
    ds = MemoryDataSource(bars)

    def _make_engine(strategy):
        return BacktestEngine(ds, strategy, initial_capital=100_000.0,
                              commission_pct=commission_pct,
                              slippage_pct=slippage_pct)

    results = {}

    ds.reset()
    bh = _make_engine(BuyAndHold())
    bh.run(progress=False)
    results["Buy & Hold"] = bh

    ds.reset()
    sma = _make_engine(SMACrossover(20, 50))
    sma.run(progress=False)
    results["SMA Crossover"] = sma

    ds.reset()
    pat = MLPatternStrategy(model_path=pat_model, confidence_threshold=threshold, lookback=60)
    ep = _make_engine(pat)
    ep.run(progress=False)
    results["ML Pattern"] = ep

    ds.reset()
    bo = MLBreakoutStrategy(model_path=pat_model, confidence_threshold=threshold, lookback=60)
    eb = _make_engine(bo)
    eb.run(progress=False)
    results["ML Breakout"] = eb

    ds.reset()
    dr = MLDirectionStrategy(
        model_path=general_dir_model, confidence_threshold=0.55, lookback=60)
    ed = _make_engine(dr)
    ed.run(progress=False)
    results["ML Direction"] = ed

    ds.reset()
    drf = MLDirectionStrategy(
        model_path=general_dir_model, confidence_threshold=0.55, lookback=60, regime_sma=200)
    edf = _make_engine(drf)
    edf.run(progress=False)
    results["ML Direction+Regime"] = edf

    ds.reset()
    drp = MLDirectionStrategy(
        model_path=dir_model, confidence_threshold=0.55, lookback=60)
    epp = _make_engine(drp)
    epp.run(progress=False)
    results["ML Direction (per-stock)"] = epp

    return results


def _format_row(name: str, data: dict) -> None:
    engine = data[name]
    pf = engine.portfolio
    eq = pf.total_equity
    ret = (eq - 100_000) / 100_000 * 100
    trades = len(pf.trades)
    sharpe = analyze(pf).sharpe_ratio
    fees = pf.total_fees
    print(f"  {name:28s}  ${eq:>9,.2f}  {ret:>7.2f}%  Sharpe {sharpe:>6.3f}  "
          f"Trades {trades:>4}  Fees ${fees:>7,.2f}")


def run_real_backtest(symbol: str | None = None, years: int = 5, threshold: float = 0.15,
                      multi: bool = False, commission_pct: float = 0.001,
                      slippage_pct: float = 0.0005):
    if symbol and symbol.upper() != "ALL" and not multi:
        _single_stock(symbol, years, threshold, commission_pct, slippage_pct)
    else:
        _multi_stock(years, threshold, commission_pct, slippage_pct)


def _single_stock(symbol: str, years: int, threshold: float,
                  commission_pct: float = 0.001, slippage_pct: float = 0.0005):
    print(f"Single Stock Deep Dive: {symbol}")
    print("=" * 55)
    bars = fetch_bars(symbol, start=f"{2026 - years}-01-01", end="2026-06-19")
    if not bars:
        print(f"No data for {symbol}")
        return
    print(f"  {len(bars)} daily bars, {bars[0].timestamp.date()} to {bars[-1].timestamp.date()}")

    print("\n[1/3] Training / loading models...")
    general_dir, general_pat = ensure_general_models(DEFAULT_SYMBOLS, years)
    print("  Pattern model (synthetic + real) loaded")
    print("  General direction model (cross-stock) loaded")

    print("  Training per-stock direction model for comparison...")
    per_stock_dir, ps_result = _train_direction_model(bars)
    print(f"    Per-stock accuracy: {ps_result['accuracy']:.1%}, "
          f"{ps_result['up_pct']:.0f}% up-bars")

    print(f"\n[2/3] Backtest (conf threshold = {threshold})...")
    results = _run_single(bars, general_pat, per_stock_dir, general_dir,
                          symbol, threshold, commission_pct, slippage_pct)

    print("-" * 75)
    for name in ["Buy & Hold", "SMA Crossover",
                  "ML Pattern", "ML Breakout",
                  "ML Direction", "ML Direction+Regime",
                  "ML Direction (per-stock)"]:
        if name in results:
            _format_row(name, results)
    print("-" * 75)

    best_name = max(results, key=lambda n: results[n].portfolio.total_equity)
    print(f"\n[3/3] Best overall: {best_name}")
    results[best_name].report()

    try:
        from .plot_trades import plot_trades
        pf = results[best_name].portfolio
        title = f"{symbol} — {best_name} (Final: ${pf.total_equity:,.2f})"
        out = f"/tmp/{symbol}_best_trades.png"
        plot_trades(bars, pf.trades, equity_curve=pf.equity_curve,
                    title=title, max_bars=500, save_path=out)
    except ImportError:
        pass


def _multi_stock(years: int, threshold: float,
                 commission_pct: float = 0.001, slippage_pct: float = 0.0005):
    print("Multi-Stock Comparison")
    print("=" * 55)
    print(f"  Period: {2026 - years}-01-01 to 2026-06-19")

    print("\n[1/3] Training general models (one-time, cross-stock)...")
    general_dir, general_pat = ensure_general_models(DEFAULT_SYMBOLS, years)

    results: dict[str, dict] = {}

    print(f"\n[2/3] Fetching & backtesting {len(DEFAULT_SYMBOLS)} symbols...")
    print(f"  (Using general cross-stock model — no per-stock training)")
    for sym in DEFAULT_SYMBOLS:
        bars = fetch_bars(sym, start=f"{2026 - years}-01-01", end="2026-06-19")
        if not bars:
            continue
        per_stock_dir, _ = _train_direction_model(bars)
        r = _run_single(bars, general_pat, per_stock_dir, general_dir,
                        sym, threshold, commission_pct, slippage_pct)
        results[sym] = r
        bh_ret = (r["Buy & Hold"].portfolio.total_equity - 100_000) / 100_000 * 100
        gn_ret = (r["ML Direction+Regime"].portfolio.total_equity - 100_000) / 100_000 * 100
        ps_ret = (r["ML Direction (per-stock)"].portfolio.total_equity - 100_000) / 100_000 * 100
        beat = "+" if gn_ret > bh_ret else ""
        print(f"  {sym:6s}  B&H {bh_ret:>6.2f}%  "
              f"GenDir {gn_ret:>6.2f}%  ({beat}{gn_ret - bh_ret:+.1f}pp)  "
              f"Per-stock {ps_ret:>6.2f}%")

    print(f"\n[3/3] Summary across {len(results)} symbols:")
    print("-" * 75)

    strategies = ["Buy & Hold", "SMA Crossover",
                   "ML Pattern", "ML Breakout",
                   "ML Direction", "ML Direction+Regime",
                   "ML Direction (per-stock)"]
    for strat in strategies:
        wins = 0
        total_ret = 0
        count = 0
        for sym, r in results.items():
            if strat in r:
                ret = (r[strat].portfolio.total_equity - 100_000) / 100_000 * 100
                total_ret += ret
                count += 1
                bh_ret = (r["Buy & Hold"].portfolio.total_equity - 100_000) / 100_000 * 100
                if ret > bh_ret:
                    wins += 1
        if count > 0:
            avg_ret = total_ret / count
            print(f"  {strat:28s}  avg return {avg_ret:>6.2f}%  beats B&H on "
                  f"{wins}/{count} symbols")
