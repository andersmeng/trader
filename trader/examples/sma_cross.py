from collections import deque

from ..core.bar import Bar
from ..core.order import Order, OrderType
from ..strategy.base import Strategy


class SMACrossover(Strategy):
    def __init__(self, fast_period: int = 10, slow_period: int = 30):
        super().__init__()
        self.fast_period = fast_period
        self.slow_period = slow_period
        self._prices: dict[str, deque[float]] = {}
        self._in_position: dict[str, bool] = {}

    def handle_bar(self, bar: Bar) -> list[Order] | None:
        sym = bar.symbol
        if sym not in self._prices:
            self._prices[sym] = deque(maxlen=self.slow_period)
            self._in_position[sym] = False

        self._prices[sym].append(bar.close)

        if len(self._prices[sym]) < self.slow_period:
            return None

        prices = list(self._prices[sym])
        fast_sma = sum(prices[-self.fast_period:]) / self.fast_period
        slow_sma = sum(prices) / self.slow_period

        orders = []
        if fast_sma > slow_sma and not self._in_position[sym]:
            qty = int(self.portfolio.cash * 0.95 / bar.close)
            if qty > 0:
                orders.append(self.buy(sym, qty))
                self._in_position[sym] = True
        elif fast_sma < slow_sma and self._in_position[sym]:
            qty = self.get_position(sym)
            if qty > 0:
                orders.append(self.sell(sym, qty))
                self._in_position[sym] = False

        return orders if orders else None


class MeanReversion(Strategy):
    def __init__(self, period: int = 20, entry_z: float = 2.0, take_profit_pct: float = 0.02):
        super().__init__()
        self.period = period
        self.entry_z = entry_z
        self.take_profit_pct = take_profit_pct
        self._prices: dict[str, deque[float]] = {}
        self._entry_price: dict[str, float] = {}

    def handle_bar(self, bar: Bar) -> list[Order] | None:
        sym = bar.symbol
        if sym not in self._prices:
            self._prices[sym] = deque(maxlen=self.period)
            self._entry_price[sym] = 0.0

        self._prices[sym].append(bar.close)

        if len(self._prices[sym]) < self.period:
            return None

        prices = list(self._prices[sym])
        mean = sum(prices) / self.period
        variance = sum((p - mean) ** 2 for p in prices) / self.period
        std = variance ** 0.5

        pos = self.get_position(sym)
        orders = []

        if pos <= 0 and std > 0:
            z_score = (bar.close - mean) / std
            if z_score > self.entry_z:
                qty = int(self.portfolio.cash * 0.5 / bar.close)
                if qty > 0:
                    orders.append(self.sell(sym, qty))
                    self._entry_price[sym] = bar.close
            elif z_score < -self.entry_z:
                qty = int(self.portfolio.cash * 0.5 / bar.close)
                if qty > 0:
                    orders.append(self.buy(sym, qty))
                    self._entry_price[sym] = bar.close

        elif pos > 0 and self._entry_price.get(sym, 0) > 0:
            pnl_pct = (bar.close - self._entry_price[sym]) / self._entry_price[sym]
            if pnl_pct > self.take_profit_pct:
                orders.append(self.sell(sym, pos))
                self._entry_price[sym] = 0.0

        return orders if orders else None


class BuyAndHold(Strategy):
    def __init__(self, allocate_pct: float = 0.95):
        super().__init__()
        self.allocate_pct = allocate_pct
        self._invested: set[str] = set()

    def handle_bar(self, bar: Bar) -> Order | None:
        if bar.symbol not in self._invested:
            qty = int(self.portfolio.cash * self.allocate_pct / bar.close)
            if qty > 0:
                self._invested.add(bar.symbol)
                return self.buy(bar.symbol, qty)
        return None
