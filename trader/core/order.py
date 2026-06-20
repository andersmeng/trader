from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto


class OrderSide(Enum):
    BUY = auto()
    SELL = auto()


class OrderType(Enum):
    MARKET = auto()
    LIMIT = auto()
    STOP = auto()
    STOP_LIMIT = auto()


class OrderStatus(Enum):
    PENDING = auto()
    FILLED = auto()
    PARTIALLY_FILLED = auto()
    CANCELLED = auto()
    REJECTED = auto()


_next_id = 0


def _next_order_id() -> int:
    global _next_id
    _next_id += 1
    return _next_id


@dataclass
class Order:
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    price: float | None = None
    stop_price: float | None = None
    status: OrderStatus = OrderStatus.PENDING
    filled_quantity: float = 0.0
    avg_fill_price: float = 0.0
    created_at: datetime = field(default_factory=datetime.now)
    filled_at: datetime | None = None
    id: int = field(default_factory=_next_order_id)

    @property
    def is_filled(self) -> bool:
        return self.status == OrderStatus.FILLED

    @property
    def remaining(self) -> float:
        return self.quantity - self.filled_quantity

    def fill(self, price: float, quantity: float | None = None, timestamp: datetime | None = None):
        fill_qty = quantity if quantity is not None else self.quantity
        new_filled = self.filled_quantity + fill_qty
        self.avg_fill_price = (
            (self.avg_fill_price * self.filled_quantity + price * fill_qty) / new_filled
            if new_filled > 0 else price
        )
        self.filled_quantity = new_filled
        self.filled_at = timestamp or datetime.now()

        if self.filled_quantity >= self.quantity - 1e-10:
            self.status = OrderStatus.FILLED
        else:
            self.status = OrderStatus.PARTIALLY_FILLED

    def cancel(self):
        self.status = OrderStatus.CANCELLED

    def reject(self):
        self.status = OrderStatus.REJECTED

    def __repr__(self) -> str:
        return (f"Order(#{self.id} {self.side.name} {self.quantity} {self.symbol} "
                f"@{self.order_type.name}, status={self.status.name})")
