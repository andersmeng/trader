from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import datetime, timedelta
import csv
import random
from pathlib import Path

from ..core.bar import Bar


class DataSource(ABC):
    @abstractmethod
    def __iter__(self) -> Iterator[Bar]:
        ...

    @abstractmethod
    def reset(self):
        ...

    @property
    @abstractmethod
    def symbols(self) -> list[str]:
        ...


class CSVDataSource(DataSource):
    def __init__(self, filepath: str | Path, symbol: str | None = None):
        self.filepath = Path(filepath)
        self.symbol = symbol or self.filepath.stem
        self._rows: list[Bar] = []
        self._index = 0
        self._load()

    def _load(self):
        with open(self.filepath) as f:
            reader = csv.DictReader(f)
            for row in reader:
                ts = datetime.fromisoformat(row.get("timestamp", row.get("time", "")))
                self._rows.append(Bar(
                    symbol=self.symbol,
                    timestamp=ts,
                    open=float(row["open"]),
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    volume=float(row.get("volume", 0)),
                    vwap=float(row["vwap"]) if "vwap" in row and row["vwap"] else None,
                ))
        self._rows.sort(key=lambda b: b.timestamp)

    def __iter__(self) -> Iterator[Bar]:
        return self

    def __next__(self) -> Bar:
        if self._index >= len(self._rows):
            raise StopIteration
        bar = self._rows[self._index]
        self._index += 1
        return bar

    def reset(self):
        self._index = 0

    @property
    def symbols(self) -> list[str]:
        return [self.symbol]


class RandomWalkDataSource(DataSource):
    def __init__(self, symbol: str = "RANDOM", start_price: float = 100.0,
                 start_time: datetime | None = None,
                 bar_count: int = 1000, interval: timedelta = timedelta(hours=1),
                 volatility: float = 0.02):
        self.symbol = symbol
        self.start_price = start_price
        self.start_time = start_time or datetime.now()
        self.bar_count = bar_count
        self.interval = interval
        self.volatility = volatility
        self._bars: list[Bar] = []
        self._index = 0
        self._generate()

    def _generate(self):
        price = self.start_price
        t = self.start_time
        for _ in range(self.bar_count):
            ret = random.gauss(0, self.volatility)
            open_p = price
            close_p = open_p * (1 + ret)
            high_p = max(open_p, close_p) * (1 + abs(random.gauss(0, self.volatility * 0.5)))
            low_p = min(open_p, close_p) * (1 - abs(random.gauss(0, self.volatility * 0.5)))
            volume = random.randint(100, 10000)
            self._bars.append(Bar(
                symbol=self.symbol, timestamp=t,
                open=open_p, high=high_p, low=low_p,
                close=close_p, volume=volume,
            ))
            price = close_p
            t += self.interval

    def __iter__(self) -> Iterator[Bar]:
        return self

    def __next__(self) -> Bar:
        if self._index >= len(self._bars):
            raise StopIteration
        bar = self._bars[self._index]
        self._index += 1
        return bar

    def reset(self):
        self._index = 0

    @property
    def symbols(self) -> list[str]:
        return [self.symbol]


class MultiSymbolDataSource(DataSource):
    def __init__(self, sources: list[DataSource], synced: bool = True):
        self._sources = sources
        self._synced = synced
        self._iterators = [iter(s) for s in sources]
        self._exhausted = [False] * len(sources)

    def __iter__(self) -> Iterator[Bar]:
        return self

    def __next__(self) -> Bar:
        if self._synced:
            bars = []
            for i, it in enumerate(self._iterators):
                try:
                    bars.append(next(it))
                except StopIteration:
                    self._exhausted[i] = True
            if all(self._exhausted):
                raise StopIteration
            if bars:
                return bars[0]
            raise StopIteration
        else:
            for i, it in enumerate(self._iterators):
                if not self._exhausted[i]:
                    try:
                        return next(it)
                    except StopIteration:
                        self._exhausted[i] = True
            raise StopIteration

    def reset(self):
        for s in self._sources:
            s.reset()
        self._iterators = [iter(s) for s in self._sources]
        self._exhausted = [False] * len(self._sources)

    @property
    def symbols(self) -> list[str]:
        return [s for source in self._sources for s in source.symbols]
