from __future__ import annotations
import time
from datetime import datetime, timedelta
from collections import defaultdict

from ..core.bar import Bar
from ..core.order import Order, OrderStatus, OrderType
from ..data.source import DataSource
from ..strategy.base import Strategy
from .base import Engine


class PaperTradeEngine(Engine):
    def __init__(self, data_source: DataSource, strategy: Strategy,
                 initial_capital: float = 100_000.0,
                 speed_multiplier: float = 1.0,
                 commission_pct: float = 0.001, slippage_pct: float = 0.0005,
                 min_commission: float = 0.0):
        super().__init__(data_source, strategy, initial_capital,
                         commission_pct, slippage_pct, min_commission)
        self.speed_multiplier = speed_multiplier
        self._pending_orders: dict[str, list[Order]] = defaultdict(list)
        self._running = False
        self._paused = False
        self._last_bar_time: datetime | None = None

    def _check_pending_orders(self, bar: Bar):
        filled = []
        for order in self._pending_orders.get(bar.symbol, []):
            if order.status in (OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.FILLED):
                continue
            if order.order_type == OrderType.LIMIT and order.price is not None:
                if order.side.name == "BUY" and bar.low <= order.price:
                    fill_price = min(order.price, bar.close)
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    filled.append(order)
                elif order.side.name == "SELL" and bar.high >= order.price:
                    fill_price = max(order.price, bar.close)
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    filled.append(order)
            elif order.order_type == OrderType.MARKET:
                adj_price, fees = self._apply_costs(order.side, bar.close, order.quantity)
                self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                filled.append(order)
        for o in filled:
            if o in self._pending_orders.get(bar.symbol, []):
                self._pending_orders[bar.symbol].remove(o)

    def _simulate_realtime_delay(self, bar: Bar):
        if self._last_bar_time is not None and self.speed_multiplier > 0:
            delta = (bar.timestamp - self._last_bar_time).total_seconds()
            if delta > 0:
                delay = delta / self.speed_multiplier
                time.sleep(min(delay, 5.0))
        self._last_bar_time = bar.timestamp

    def run(self, loop: bool = False, max_bars: int | None = None):
        self._running = True
        self.strategy.on_start()

        bars_processed = 0
        order_buffer: list[Order] = []

        original_next = self.strategy.handle_bar

        def patched_handle_bar(bar: Bar):
            result = original_next(bar)
            if isinstance(result, Order):
                order_buffer.append(result)
            elif isinstance(result, list):
                order_buffer.extend(result)
            return result

        self.strategy.handle_bar = patched_handle_bar

        try:
            while self._running:
                bar_count = 0
                for bar in self.data_source:
                    if not self._running:
                        break
                    if max_bars and bars_processed >= max_bars:
                        self._running = False
                        break

                    while self._paused and self._running:
                        time.sleep(0.1)

                    self._simulate_realtime_delay(bar)
                    order_buffer.clear()
                    self._handle_bar(bar)
                    self._check_pending_orders(bar)

                    for order in order_buffer:
                        self._process_order(order, bar)
                        if order.status != OrderStatus.FILLED:
                            self._pending_orders[bar.symbol].append(order)

                    bars_processed += 1
                    bar_count += 1

                if not loop or not self._running:
                    break
                self.data_source.reset()

        except KeyboardInterrupt:
            print("\nPaper trade stopped by user.")

        self.strategy.handle_bar = original_next
        self.strategy.on_stop()
        self._running = False

        print(f"Paper trade completed. Bars processed: {bars_processed}")
        print(f"Final equity: ${self.portfolio.total_equity:,.2f}")
        return self.portfolio

    def pause(self):
        self._paused = True
        print("Paper trading paused.")

    def resume(self):
        self._paused = False
        print("Paper trading resumed.")

    def stop(self):
        self._running = False
        print("Paper trading stopping...")
