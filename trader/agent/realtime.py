"""
Real-time paper trading agent that polls Yahoo Finance every N minutes,
evaluates ML signals across a pool of stocks, and executes paper trades.

Multi-exchange aware — auto-detects US / Nordic exchanges from symbol suffixes:
  - no suffix = US (ET 9:30-16:00)
  - .CO = Copenhagen (CET 9:00-17:00)
  - .ST = Stockholm (CET 9:00-17:30)
  - .HE = Helsinki (EET 10:00-18:30)
  - .OL = Oslo (CET 9:00-17:30)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import yfinance as yf
import numpy as np

from ..core.bar import Bar
from ..core.exchange import detect_exchange, aggregate_status, ExchangeConfig
from ..ml.features import FeatureExtractor
from ..ml.direction import DirectionModel
from ..ml.model import TradingModel
from ..ml.general_trainer import ensure_general_models


class PaperTradingAgent:
    def __init__(
        self,
        symbols: list[str],
        initial_capital: float = 100_000.0,
        interval_minutes: int = 5,
        data_lookback: str = "5d",
        dir_threshold: float = 0.55,
        stop_loss_pct: float = 0.03,
        take_profit_pct: float = 0.05,
        max_positions: int = 5,
        state_path: str = "/tmp/agent_state.json",
        dir_model_path: str = "/tmp/general_dir_model.pkl",
        pat_model_path: str = "/tmp/general_pat_model.pkl",
        train_years: int = 5,
        verbose: bool = True,
        train_symbols: Optional[list[str]] = None,
    ):
        self.symbols = symbols
        self.train_symbols = train_symbols or symbols
        self.initial_capital = initial_capital
        self.interval_minutes = interval_minutes
        self.data_lookback = data_lookback
        self.dir_threshold = dir_threshold
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_positions = max_positions
        self.state_path = state_path
        self.dir_model_path = dir_model_path
        self.pat_model_path = pat_model_path
        self.verbose = verbose

        self.cash = initial_capital
        self.positions: dict[str, dict] = {}
        self.trade_log: list[dict] = []
        self._fe: dict[str, FeatureExtractor] = {}
        self._last_ts: dict[str, Optional[datetime]] = {}
        self._skip_until: dict[str, Optional[datetime]] = {}
        self._start_time = datetime.now()
        self._poll_count = 0

        # per-symbol exchange lookup
        self._exchanges: dict[str, ExchangeConfig] = {
            sym: detect_exchange(sym) for sym in symbols
        }
        self._exchange_open_status: dict[str, Optional[bool]] = {}
        for ex in set(self._exchanges.values()):
            self._exchange_open_status[ex.name] = None

        self._log("Loading / training general ML models...")
        dir_p, pat_p = ensure_general_models(
            self.train_symbols, years=train_years,
            dir_path=self.dir_model_path,
            pat_path=self.pat_model_path,
        )
        self._dir_model = DirectionModel()
        self._dir_model.load(dir_p)
        self._pat_model = TradingModel()
        self._pat_model.load(pat_p)
        self._log(f"  Direction model loaded  (threshold ≥ {dir_threshold})")
        self._log(f"  Pattern model loaded")

        # summary of exchanges detected
        seen = set()
        for sym, ex in self._exchanges.items():
            if ex.name not in seen:
                seen.add(ex.name)
                self._log(f"  {ex.name:12s}  {ex.suffix or '(none)':6s}  "
                          f"{ex.open_hour:02d}:{ex.open_minute:02d}–"
                          f"{ex.close_hour:02d}:{ex.close_minute:02d} local")
        self._log(f"  {len(seen)} exchange(s) configured")

        self._load_state()

    # ── public ──────────────────────────────────────────────

    def run(self):
        self._log(f"Paper trading agent started — {len(self.symbols)} symbols, "
                  f"{self.interval_minutes}min interval")
        self._log(f"  Portfolio: ${self.cash:,.2f}, "
                  f"{len(self.positions)} open positions")
        self._log(f"  Press Ctrl+C to stop\n")
        try:
            while True:
                self._poll()
                self._poll_count += 1
                self._save_state()
                if self.verbose:
                    self._print_summary()
                time.sleep(self.interval_minutes * 60)
        except KeyboardInterrupt:
            self._log("\nAgent stopped by user.")
            self._save_state()
            self._print_summary()

    @property
    def total_equity(self) -> float:
        pos_value = sum(
            p["quantity"] * p.get("current_price", p["entry_price"])
            for p in self.positions.values()
        )
        return self.cash + pos_value

    # ── polling ─────────────────────────────────────────────

    def _poll(self):
        active_count = 0
        for symbol in self.symbols:
            ex = self._exchanges[symbol]
            open_now = ex.is_open()
            was_open = self._exchange_open_status[ex.name]

            if was_open is False and open_now:
                self._log(f"  >>> {ex.name} opened <<<")
            elif was_open is True and not open_now:
                self._log(f"  >>> {ex.name} closed — sleeping <<<")

            self._exchange_open_status[ex.name] = open_now

            if not open_now:
                continue
            active_count += 1

            skip = self._skip_until.get(symbol)
            if skip and datetime.now() < skip:
                continue
            try:
                self._process_symbol(symbol)
                self._skip_until[symbol] = None
            except Exception as e:
                self._log(f"  [{symbol}] Error: {e}")
                self._skip_until[symbol] = datetime.now() + timedelta(minutes=15)

        if active_count == 0:
            # no markets open — consume less CPU by sleeping a bit extra
            pass

    def _process_symbol(self, symbol: str):
        bars = self._fetch_5m_bars(symbol)
        if not bars:
            return

        new_bars = self._filter_new_bars(bars, symbol)
        if not new_bars:
            return

        last_bar = new_bars[-1]
        self._last_ts[symbol] = last_bar.timestamp

        fe = self._fe.get(symbol)
        if fe is None:
            fe = FeatureExtractor()
            for b in bars[:-60]:
                fe.update(b)
            self._fe[symbol] = fe

        for b in new_bars:
            fe.update(b)

        if not fe.ready:
            return

        features = fe.extract()
        if features.size == 0:
            return

        pred = self._dir_model.predict(features)
        conf = self._dir_model.confidence(features)

        if symbol in self.positions:
            self._check_exit(symbol, pred, conf, last_bar)
        else:
            self._check_entry(symbol, pred, conf, last_bar)

    # ── entry / exit logic ──────────────────────────────────

    def _check_entry(self, symbol: str, pred: int, conf: float, bar: Bar):
        if len(self.positions) >= self.max_positions:
            return
        if pred != 1 or conf < self.dir_threshold:
            return

        qty = self._calc_quantity(bar.close)
        if qty <= 0:
            return

        cost = qty * bar.close
        self.cash -= cost
        self.positions[symbol] = {
            "quantity": qty,
            "entry_price": bar.close,
            "entry_time": bar.timestamp.isoformat(),
            "current_price": bar.close,
        }
        self.trade_log.append({
            "t": bar.timestamp.isoformat(),
            "symbol": symbol, "side": "BUY",
            "qty": qty, "price": round(bar.close, 2),
        })
        self._log(f"  BUY  {symbol:6s}  {qty:>5} @ ${bar.close:>8.2f}  "
                  f"(conf {conf:.0%})  cash: ${self.cash:,.0f}")

    def _check_exit(self, symbol: str, pred: int, conf: float, bar: Bar):
        pos = self.positions[symbol]
        pos["current_price"] = bar.close
        ret = (bar.close - pos["entry_price"]) / pos["entry_price"]

        reason = None
        if ret <= -self.stop_loss_pct:
            reason = "stop_loss"
        elif ret >= self.take_profit_pct:
            reason = "take_profit"
        elif pred == 0 and conf >= self.dir_threshold:
            reason = "signal"

        if reason:
            self._sell(symbol, pos["quantity"], bar.close, bar.timestamp, reason)

    def _sell(self, symbol: str, qty: float, price: float,
              timestamp: datetime, reason: str):
        pos = self.positions.pop(symbol)
        revenue = qty * price
        pnl = revenue - qty * pos["entry_price"]
        pnl_pct = (price - pos["entry_price"]) / pos["entry_price"] * 100
        self.cash += revenue
        self.trade_log.append({
            "t": timestamp.isoformat(),
            "symbol": symbol, "side": "SELL",
            "qty": qty, "price": round(price, 2),
            "pnl": round(pnl, 2), "reason": reason,
        })
        sign = "+" if pnl >= 0 else ""
        self._log(f"  SELL {symbol:6s}  {qty:>5} @ ${price:>8.2f}  "
                  f"PnL {sign}${pnl:>+.2f} ({pnl_pct:>+.2f}%)  "
                  f"[{reason}]  cash: ${self.cash:,.0f}")

    # ── helpers ─────────────────────────────────────────────

    def _fetch_5m_bars(self, symbol: str) -> list[Bar]:
        try:
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=self.data_lookback, interval="5m")
            if df.empty:
                return []
            bars = []
            for idx, row in df.iterrows():
                ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
                bars.append(Bar(
                    symbol=symbol,
                    timestamp=ts,
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                ))
            return bars
        except Exception as e:
            self._log(f"  [{symbol}] fetch error: {e}")
            return []

    def _filter_new_bars(self, bars: list[Bar], symbol: str) -> list[Bar]:
        last = self._last_ts.get(symbol)
        if last is None:
            return bars[-100:] if len(bars) > 100 else bars
        return [b for b in bars if b.timestamp > last]

    def _calc_quantity(self, price: float) -> int:
        if price <= 0 or self.cash <= 0:
            return 0
        slots = max(1, self.max_positions - len(self.positions))
        max_per_pos = self.cash * 0.95 / slots
        return int(max_per_pos / price)

    def _log(self, msg: str):
        if self.verbose:
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {msg}", flush=True)

    # ── state persistence ───────────────────────────────────

    def _save_state(self):
        state = {
            "cash": self.cash,
            "positions": {
                sym: {k: v for k, v in pos.items()}
                for sym, pos in self.positions.items()
            },
            "trade_log": self.trade_log[-2000:],
            "poll_count": self._poll_count,
        }
        with open(self.state_path, "w") as f:
            json.dump(state, f, indent=2, default=str)

    def _load_state(self):
        path = Path(self.state_path)
        if not path.exists():
            return
        try:
            with open(path) as f:
                state = json.load(f)
            self.cash = float(state.get("cash", self.initial_capital))
            self.positions = state.get("positions", {})
            self.trade_log = state.get("trade_log", [])
            self._poll_count = state.get("poll_count", 0)
            self._log(f"  Restored state: ${self.cash:,.2f} cash, "
                      f"{len(self.positions)} positions, "
                      f"{len(self.trade_log)} historical trades")
        except Exception as e:
            self._log(f"  State load error: {e}")

    def _print_summary(self):
        elapsed = datetime.now() - self._start_time
        hours = elapsed.total_seconds() / 3600
        eq = self.total_equity
        ret = (eq - self.initial_capital) / self.initial_capital * 100
        n_trades = len([t for t in self.trade_log if t.get("side") == "SELL"])
        wins = len([t for t in self.trade_log
                     if t.get("side") == "SELL" and t.get("pnl", 0) > 0])
        wr = wins / n_trades * 100 if n_trades > 0 else 0
        status = aggregate_status(self.symbols)
        self._log(
            f"{status}  "
            f"Eq ${eq:>9,.2f}  ({ret:>+.2f}%)  "
            f"cash ${self.cash:>9,.2f}  "
            f"pos {len(self.positions)}/{self.max_positions}  "
            f"trades {n_trades} ({wr:.0f}% win)  "
            f"polls {self._poll_count}  up {hours:.1f}h")
