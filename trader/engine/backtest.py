from __future__ import annotations
from collections import defaultdict

from ..core.bar import Bar
from ..core.order import Order, OrderStatus, OrderType
from ..data.source import DataSource
from ..strategy.base import Strategy
from .base import Engine


class BacktestEngine(Engine):
    def __init__(self, data_source: DataSource, strategy: Strategy,
                 initial_capital: float = 100_000.0,
                 commission_pct: float = 0.001, slippage_pct: float = 0.0005,
                 min_commission: float = 0.0):
        super().__init__(data_source, strategy, initial_capital,
                         commission_pct, slippage_pct, min_commission)
        self._completed_orders: list[Order] = []
        self._pending_orders: list[Order] = []

    def _check_pending_orders(self, bar: Bar):
        still_pending = []
        for order in self._pending_orders:
            if order.status == OrderStatus.CANCELLED or order.status == OrderStatus.REJECTED:
                continue
            if order.status == OrderStatus.FILLED:
                self._completed_orders.append(order)
                continue
            if order.order_type == OrderType.LIMIT and order.price is not None:
                if order.side.name == "BUY" and bar.low <= order.price:
                    fill_price = min(order.price, bar.close)
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    self._completed_orders.append(order)
                elif order.side.name == "SELL" and bar.high >= order.price:
                    fill_price = max(order.price, bar.close)
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    self._completed_orders.append(order)
                else:
                    still_pending.append(order)
            elif order.order_type == OrderType.STOP and order.stop_price is not None:
                if order.side.name == "BUY" and bar.high >= order.stop_price:
                    fill_price = bar.close
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    self._completed_orders.append(order)
                elif order.side.name == "SELL" and bar.low <= order.stop_price:
                    fill_price = bar.close
                    adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                    self._completed_orders.append(order)
                else:
                    still_pending.append(order)
            else:
                still_pending.append(order)
        self._pending_orders = still_pending

    def run(self, progress: bool = True):
        self.strategy.on_start()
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

        bars_processed = 0
        total_bars = 0
        try:
            for _ in self.data_source:
                total_bars += 1
        except (StopIteration, RuntimeError):
            pass
        self.data_source.reset()

        for bar in self.data_source:
            bars_processed += 1
            if progress and total_bars > 0 and bars_processed % max(1, total_bars // 20) == 0:
                pct = bars_processed / total_bars * 100
                print(f"\rBacktest: {pct:.0f}% ({bars_processed}/{total_bars})", end="", flush=True)

            order_buffer.clear()
            self._handle_bar(bar)
            self._check_pending_orders(bar)

            for order in order_buffer:
                self._process_order(order, bar)
                if order.status != OrderStatus.FILLED:
                    self._pending_orders.append(order)

        self.strategy.handle_bar = original_next
        self.strategy.on_stop()

        if progress:
            print(f"\rBacktest: 100% ({bars_processed}/{total_bars})")
            print(f"Completed. Final equity: ${self.portfolio.total_equity:,.2f}")

        return self.portfolio
