from dataclasses import dataclass
from datetime import datetime


@dataclass
class Bar:
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: float | None = None

    @property
    def spread(self) -> float:
        return self.high - self.low

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2

    def __repr__(self) -> str:
        return (f"Bar(symbol={self.symbol}, time={self.timestamp}, "
                f"O={self.open:.2f}, H={self.high:.2f}, "
                f"L={self.low:.2f}, C={self.close:.2f}, V={self.volume:.0f})")
