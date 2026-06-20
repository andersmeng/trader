from __future__ import annotations
from abc import ABC, abstractmethod
from collections import defaultdict

from ..core.bar import Bar
from ..core.order import Order, OrderSide, OrderType
from ..core.portfolio import Portfolio


class Strategy(ABC):
    def __init__(self):
        self.portfolio: Portfolio | None = None
        self._bars: dict[str, list[Bar]] = defaultdict(list)
        self.name = self.__class__.__name__

    def attach_portfolio(self, portfolio: Portfolio):
        self.portfolio = portfolio

    @property
    def current_bars(self) -> dict[str, Bar]:
        return {sym: bars[-1] for sym, bars in self._bars.items() if bars}

    def on_bar(self, bar: Bar):
        self._bars[bar.symbol].append(bar)
        self.handle_bar(bar)

    @abstractmethod
    def handle_bar(self, bar: Bar):
        ...

    def buy(self, symbol: str, quantity: float, order_type: OrderType = OrderType.MARKET,
            price: float | None = None) -> Order:
        order = Order(symbol=symbol, side=OrderSide.BUY, quantity=quantity,
                      order_type=order_type, price=price)
        return order

    def sell(self, symbol: str, quantity: float, order_type: OrderType = OrderType.MARKET,
             price: float | None = None) -> Order:
        order = Order(symbol=symbol, side=OrderSide.SELL, quantity=quantity,
                      order_type=order_type, price=price)
        return order

    def get_position(self, symbol: str) -> float:
        if self.portfolio and symbol in self.portfolio.positions:
            return self.portfolio.positions[symbol].quantity
        return 0.0

    def get_bars(self, symbol: str, n: int = 10) -> list[Bar]:
        bars = self._bars.get(symbol, [])
        return bars[-n:]

    def on_start(self):
        pass

    def on_stop(self):
        pass
