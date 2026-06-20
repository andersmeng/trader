from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable

from ..core.bar import Bar
from ..core.order import Order, OrderSide, OrderType, OrderStatus
from ..core.portfolio import Portfolio
from ..data.source import DataSource
from ..strategy.base import Strategy
from ..metrics.performance import analyze, print_report


class Engine(ABC):
    def __init__(self, data_source: DataSource, strategy: Strategy,
                 initial_capital: float = 100_000.0,
                 commission_pct: float = 0.001, slippage_pct: float = 0.0005,
                 min_commission: float = 0.0):
        self.data_source = data_source
        self.portfolio = Portfolio(initial_capital)
        self.strategy = strategy
        self.strategy.attach_portfolio(self.portfolio)
        self._running = False
        self._on_trade: Callable | None = None
        self._on_bar: Callable | None = None
        self._on_order: Callable | None = None
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct
        self.min_commission = min_commission

    def on_trade(self, callback: Callable):
        self._on_trade = callback

    def on_bar_event(self, callback: Callable):
        self._on_bar = callback

    def on_order_event(self, callback: Callable):
        self._on_order = callback

    def _apply_costs(self, side: OrderSide, price: float, quantity: float) -> tuple[float, float]:
        if side == OrderSide.BUY:
            adj_price = price * (1 + self.slippage_pct)
        else:
            adj_price = price * (1 - self.slippage_pct)
        trade_value = adj_price * quantity
        commission = max(trade_value * self.commission_pct, self.min_commission)
        return adj_price, commission

    def _process_order(self, order: Order, bar: Bar) -> Order:
        if order.order_type == OrderType.MARKET:
            fill_price = bar.close
            adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
            if order.side == OrderSide.BUY:
                if self.portfolio.cash >= order.quantity * adj_price + fees:
                    self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
                else:
                    max_qty = self.portfolio.cash / (adj_price + fees / max(order.quantity, 1))
                    if max_qty > 0:
                        max_qty = int(max_qty)
                        _, fees = self._apply_costs(order.side, fill_price, max_qty)
                        self.portfolio.process_fill(order, adj_price, max_qty, bar.timestamp, fees=fees)
                    else:
                        order.reject()
            else:
                pos_qty = self.portfolio.positions.get(order.symbol, type('', (), {'quantity': 0})()).quantity
                fill_qty = min(order.quantity, pos_qty)
                if fill_qty > 0:
                    adj_price, fees = self._apply_costs(order.side, fill_price, fill_qty)
                    self.portfolio.process_fill(order, adj_price, fill_qty, bar.timestamp, fees=fees)
                else:
                    order.reject()

        elif order.order_type == OrderType.LIMIT and order.price is not None:
            if order.side == OrderSide.BUY and bar.low <= order.price:
                fill_price = min(order.price, bar.close)
                adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
            elif order.side == OrderSide.SELL and bar.high >= order.price:
                fill_price = max(order.price, bar.close)
                adj_price, fees = self._apply_costs(order.side, fill_price, order.quantity)
                self.portfolio.process_fill(order, adj_price, timestamp=bar.timestamp, fees=fees)
            else:
                order.status = OrderStatus.PENDING

        if self._on_order:
            self._on_order(order)
        return order

    def _handle_bar(self, bar: Bar):
        self.portfolio.update_price(bar.symbol, bar.close)
        self.strategy.on_bar(bar)
        self.portfolio.record_equity(bar.timestamp)
        if self._on_bar:
            self._on_bar(bar)

    def _place_orders(self, orders: list[Order], current_bar: Bar):
        for order in orders:
            self._process_order(order, current_bar)

    @abstractmethod
    def run(self, **kwargs):
        ...

    def report(self):
        report = analyze(self.portfolio)
        print_report(report)
        return report
