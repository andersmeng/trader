from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from collections import defaultdict

from .order import Order, OrderSide, OrderStatus


@dataclass
class Position:
    symbol: str
    quantity: float = 0.0
    cost_basis: float = 0.0

    @property
    def market_value(self, current_price: float) -> float:
        return self.quantity * current_price

    @property
    def unrealized_pnl(self, current_price: float) -> float:
        return (current_price - self.cost_basis) * self.quantity

    def __repr__(self) -> str:
        return (f"Position({self.symbol}: qty={self.quantity:.4f}, "
                f"cost={self.cost_basis:.2f})")


@dataclass
class TradeRecord:
    symbol: str
    side: OrderSide
    quantity: float
    price: float
    timestamp: datetime
    order_id: int
    pnl: float = 0.0
    pnl_pct: float = 0.0


class Portfolio:
    def __init__(self, initial_capital: float = 100_000.0):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.positions: dict[str, Position] = {}
        self.trades: list[TradeRecord] = []
        self.equity_curve: list[tuple[datetime, float]] = []
        self.total_fees: float = 0.0
        self._pending_orders: list[Order] = []
        self._last_prices: dict[str, float] = {}

    @property
    def total_equity(self) -> float:
        return self._compute_equity(self._last_prices)

    def compute_equity(self, prices: dict[str, float]) -> float:
        return self._compute_equity(prices)

    def _compute_equity(self, prices: dict[str, float]) -> float:
        pos_value = sum(
            p.quantity * prices.get(sym, p.cost_basis)
            for sym, p in self.positions.items()
        )
        return self.cash + pos_value

    @property
    def total_unrealized_pnl(self) -> float:
        return self._compute_unrealized_pnl(self._last_prices)

    def compute_unrealized_pnl(self, prices: dict[str, float]) -> float:
        return self._compute_unrealized_pnl(prices)

    def _compute_unrealized_pnl(self, prices: dict[str, float]) -> float:
        return sum(
            p.unrealized_pnl(prices.get(sym, p.cost_basis))
            for sym, p in self.positions.items()
        )

    @property
    def total_realized_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def total_pnl(self) -> float:
        return self.total_realized_pnl + self.total_unrealized_pnl

    def compute_pnl(self, prices: dict[str, float]) -> float:
        return self.total_realized_pnl + self.compute_unrealized_pnl(prices)

    @property
    def return_pct(self) -> float:
        return (self.total_equity - self.initial_capital) / self.initial_capital * 100

    def compute_return_pct(self, prices: dict[str, float]) -> float:
        return (self.compute_equity(prices) - self.initial_capital) / self.initial_capital * 100

    def update_price(self, symbol: str, price: float):
        self._last_prices[symbol] = price

    def record_equity(self, timestamp: datetime, prices: dict[str, float] | None = None):
        eq = self.compute_equity(prices) if prices else self.total_equity
        self.equity_curve.append((timestamp, eq))

    def can_afford(self, symbol: str, quantity: float, price: float) -> bool:
        return self.cash >= quantity * price

    def process_fill(self, order: Order, price: float, quantity: float | None = None,
                     timestamp: datetime | None = None, fees: float = 0.0):
        ts = timestamp or datetime.now()
        fill_qty = quantity if quantity is not None else order.quantity
        self.total_fees += fees

        if order.side == OrderSide.BUY:
            cost = fill_qty * price + fees
            self.cash -= cost
            if order.symbol not in self.positions:
                self.positions[order.symbol] = Position(symbol=order.symbol)
            pos = self.positions[order.symbol]
            new_qty = pos.quantity + fill_qty
            pos.cost_basis = (
                (pos.cost_basis * pos.quantity + cost) / new_qty
                if new_qty > 0 else price
            )
            pos.quantity = new_qty
            self.trades.append(TradeRecord(
                symbol=order.symbol, side=OrderSide.BUY,
                quantity=fill_qty, price=price, timestamp=ts,
                order_id=order.id
            ))
        else:
            if order.symbol not in self.positions:
                return
            pos = self.positions[order.symbol]
            if pos.quantity < fill_qty:
                fill_qty = pos.quantity
            revenue = fill_qty * price - fees
            self.cash += revenue
            realized = (price - pos.cost_basis) * fill_qty
            realized_pct = (price - pos.cost_basis) / pos.cost_basis * 100 if pos.cost_basis != 0 else 0
            pos.quantity -= fill_qty
            if pos.quantity <= 1e-10:
                del self.positions[order.symbol]
            else:
                pos.cost_basis = pos.cost_basis
            self.trades.append(TradeRecord(
                symbol=order.symbol, side=OrderSide.SELL,
                quantity=fill_qty, price=price, timestamp=ts,
                order_id=order.id, pnl=realized, pnl_pct=realized_pct
            ))

        order.fill(price, fill_qty, ts)
        self._last_prices[order.symbol] = price

    def __repr__(self) -> str:
        return (f"Portfolio(cash={self.cash:.2f}, equity={self.total_equity:.2f}, "
                f"positions={len(self.positions)}, trades={len(self.trades)})")
