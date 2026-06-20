#!/usr/bin/env python3
from trader.examples.run_backtest import run_backtest_example
from trader.examples.run_paper import run_paper_example
from trader.examples.run_ml import train_and_backtest
from trader.examples.run_real import run_real_backtest
from trader.data.source import RandomWalkDataSource, CSVDataSource
from trader.engine.backtest import BacktestEngine
from trader.examples.sma_cross import SMACrossover, MeanReversion, BuyAndHold


def _add_cost_args(parser):
    parser.add_argument("--commission", type=float, default=0.001,
                        help="Commission as fraction of trade value (default: 0.001)")
    parser.add_argument("--slippage", type=float, default=0.0005,
                        help="Slippage as fraction of price (default: 0.0005)")
    return parser


def main():
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="Trading Framework CLI")
    parser.add_argument("command", nargs="?", default=None,
                        choices=["backtest", "paper", "ml", "real", "csv", "compare", "plot", "train", "live"],
                        help="Command to run")

    args, remaining = parser.parse_known_args()

    if args.command is None:
        print("Usage:")
        print("  python main.py backtest          Run backtest on synthetic data")
        print("  python main.py paper             Paper trade simulation")
        print("  python main.py ml                Train ML model + synthetic backtest")
        print("  python main.py real [options]    Backtest ML on real Yahoo Finance data")
        print("  python main.py csv <filepath>    Backtest with your CSV data")
        print("  python main.py compare           Compare multiple strategies")
        print("  python main.py plot [symbol]    Plot trades for best ML strategy")
        print("  python main.py train             Pre-train general cross-stock models")
        print("  python main.py live <symbols>    Real-time paper trading agent (5min)")
        print()
        print("Exchange suffixes (auto-detected):")
        print("  (none) = US (ET 9:30-16:00)    .CO = Copenhagen (CET 9:00-17:00)")
        print("  .ST    = Stockholm (CET 9-17:30)   .HE = Helsinki (EET 10-18:30)")
        print("  .OL    = Oslo (CET 9-17:30)")
        print()
        print("Options:")
        print("  --commission PCT   Commission as fraction (default: 0.001)")
        print("  --slippage PCT     Slippage as fraction (default: 0.0005)")
        print()
        print("Examples:")
        print("  python main.py backtest")
        print("  python main.py ml")
        print("  python main.py real")
        print("  python main.py real AAPL --commission 0.002")
        print("  python main.py real SPY 3 --slippage 0.001")
        print("  python main.py csv data/AAPL.csv")
        print("  python main.py live AAPL MSFT NOVO-B.CO EQNR.OL VOLV-B.ST NOKIA.HE")
        return

    command = args.command

    if command == "backtest":
        run_backtest_example()

    elif command == "paper":
        run_paper_example()

    elif command == "ml":
        train_and_backtest()

    elif command == "real":
        p = argparse.ArgumentParser()
        p.add_argument("symbol", nargs="?", default="AAPL")
        p.add_argument("years", nargs="?", type=int, default=5)
        p.add_argument("threshold", nargs="?", type=float, default=0.15)
        _add_cost_args(p)
        rargs = p.parse_args(remaining)
        multi = rargs.symbol.upper() == "ALL"
        run_real_backtest(symbol=rargs.symbol if not multi else None,
                          years=rargs.years, threshold=rargs.threshold,
                          multi=multi,
                          commission_pct=rargs.commission,
                          slippage_pct=rargs.slippage)

    elif command == "csv":
        p = argparse.ArgumentParser()
        p.add_argument("filepath")
        p.add_argument("symbol", nargs="?", default=None)
        _add_cost_args(p)
        rargs = p.parse_args(remaining)
        data = CSVDataSource(rargs.filepath, symbol=rargs.symbol)
        strategy = SMACrossover(fast_period=10, slow_period=30)
        engine = BacktestEngine(data, strategy, initial_capital=100_000.0,
                                commission_pct=rargs.commission,
                                slippage_pct=rargs.slippage)
        engine.run(progress=True)
        engine.report()

    elif command == "compare":
        data = RandomWalkDataSource(symbol="ACME", bar_count=2000, volatility=0.015)

        strategies = [
            ("Buy & Hold", BuyAndHold()),
            ("SMA Crossover (10, 30)", SMACrossover(10, 30)),
            ("SMA Crossover (20, 50)", SMACrossover(20, 50)),
            ("Mean Reversion (z=2)", MeanReversion(20, 2.0)),
        ]

        for name, strategy in strategies:
            data.reset()
            engine = BacktestEngine(data, strategy, initial_capital=100_000.0)
            engine.run(progress=False)
            eq = engine.portfolio.total_equity
            ret = (eq - 100_000) / 100_000 * 100
            trades = len(engine.portfolio.trades)
            print(f"  {name:30s}  Final: ${eq:>10,.2f}  Return: {ret:>7.2f}%  Trades: {trades}")

    elif command == "plot":
        p = argparse.ArgumentParser()
        p.add_argument("symbol", nargs="?", default="AAPL")
        p.add_argument("years", nargs="?", type=int, default=3)
        p.add_argument("--strategy", type=str, default=None,
                       help="Strategy name (default: auto-select best)")
        p.add_argument("--max-bars", type=int, default=500,
                       help="Max bars to show (default: 500)")
        p.add_argument("--output", type=str, default=None,
                       help="Save path for plot image")
        _add_cost_args(p)
        rargs = p.parse_args(remaining)
        from trader.examples.run_plot import run_plot
        run_plot(symbol=rargs.symbol, years=rargs.years,
                 strategy_name=rargs.strategy,
                 max_bars=rargs.max_bars, save_path=rargs.output,
                 commission_pct=rargs.commission,
                 slippage_pct=rargs.slippage)

    elif command == "train":
        print("Pre-training general cross-stock models...")
        print("=" * 55)
        from trader.ml.general_trainer import ensure_general_models
        from trader.examples.run_real import DEFAULT_SYMBOLS
        ensure_general_models(DEFAULT_SYMBOLS, years=5, force=True)

    elif command == "live":
        p = argparse.ArgumentParser()
        p.add_argument("symbols", nargs="+", default=["AAPL", "MSFT", "GOOGL"],
                       help="Stock symbols (use suffixes for Nordic: NOVO-B.CO, EQNR.OL, VOLV-B.ST, NOKIA.HE)")
        p.add_argument("--capital", type=float, default=100_000.0,
                       help="Initial capital (default: 100000)")
        p.add_argument("--interval", type=int, default=5,
                       help="Poll interval in minutes (default: 5)")
        p.add_argument("--threshold", type=float, default=0.55,
                       help="Direction model confidence threshold (default: 0.55)")
        p.add_argument("--stop-loss", type=float, default=0.03,
                       help="Stop loss fraction (default: 0.03)")
        p.add_argument("--take-profit", type=float, default=0.05,
                       help="Take profit fraction (default: 0.05)")
        p.add_argument("--max-positions", type=int, default=5,
                       help="Max concurrent positions (default: 5)")
        p.add_argument("--state", type=str, default="/tmp/agent_state.json",
                       help="State file path")
        p.add_argument("--train-symbols", nargs="+", default=None,
                       help="Symbols for model training (default: same as monitored)")
        p.add_argument("--quiet", action="store_true",
                       help="Suppress per-poll output")
        rargs = p.parse_args(remaining)
        from trader.agent.realtime import PaperTradingAgent
        train_syms = rargs.train_symbols or rargs.symbols
        agent = PaperTradingAgent(
            symbols=rargs.symbols,
            train_symbols=train_syms,
            initial_capital=rargs.capital,
            interval_minutes=rargs.interval,
            dir_threshold=rargs.threshold,
            stop_loss_pct=rargs.stop_loss,
            take_profit_pct=rargs.take_profit,
            max_positions=rargs.max_positions,
            state_path=rargs.state,
            verbose=not rargs.quiet,
        )
        agent.run()

    else:
        print(f"Unknown command: {command}")
        print("Use: backtest, paper, ml, real, csv, compare, plot, train, or live")


if __name__ == "__main__":
    main()
