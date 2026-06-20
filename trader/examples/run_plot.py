from ..data.fetcher import fetch_bars
from ..ml.general_trainer import ensure_general_models
from .run_real import DEFAULT_SYMBOLS, _train_direction_model, _run_single
from .plot_trades import plot_trades


def run_plot(symbol="AAPL", years=3, threshold=0.15,
             commission_pct=0.001, slippage_pct=0.0005,
             strategy_name=None, max_bars=500, save_path=None):
    print(f"Generating trade plot for {symbol}")
    print("=" * 55)

    bars = fetch_bars(symbol,
                      start=f"{2026 - years}-01-01",
                      end="2026-06-19")
    if not bars:
        print(f"No data for {symbol}")
        return

    print(f"  {len(bars)} daily bars, "
          f"{bars[0].timestamp.date()} to {bars[-1].timestamp.date()}")

    print("\n[1/3] Loading general models...")
    general_dir, general_pat = ensure_general_models(DEFAULT_SYMBOLS, years)

    per_stock_dir, dir_result = _train_direction_model(bars)
    print(f"  Per-stock direction model: {dir_result['accuracy']:.1%} accuracy")

    print(f"\n[2/3] Backtesting...")
    results = _run_single(bars, general_pat, per_stock_dir, general_dir,
                          symbol, threshold, commission_pct, slippage_pct)

    print("-" * 75)
    for name in ["Buy & Hold", "SMA Crossover",
                  "ML Pattern", "ML Breakout",
                  "ML Direction", "ML Direction+Regime",
                  "ML Direction (per-stock)"]:
        if name in results:
            eng = results[name]
            pf = eng.portfolio
            eq = pf.total_equity
            ret = (eq - 100_000) / 100_000 * 100
            trades_n = len(pf.trades)
            print(f"  {name:28s}  ${eq:>9,.2f}  {ret:>7.2f}%  Trades {trades_n:>4}")
    print("-" * 75)

    if strategy_name and strategy_name in results:
        best_name = strategy_name
    else:
        best_name = max(results,
                        key=lambda n: results[n].portfolio.total_equity)

    engine = results[best_name]
    pf = engine.portfolio
    ret = (pf.total_equity - 100_000) / 100_000 * 100

    print(f"\n[3/3] Best strategy: {best_name}"
          f"  (${pf.total_equity:,.2f}, {ret:+.2f}%)")

    title = f"{symbol} — {best_name}"
    out = (save_path or
           f"/tmp/{symbol}_{best_name.replace(' ', '_').replace('+', 'p')}"
           f"_trades.png")

    plot_trades(
        bars=bars,
        trades=pf.trades,
        equity_curve=pf.equity_curve,
        title=title,
        max_bars=max_bars,
        save_path=out,
    )
