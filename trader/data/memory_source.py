from ..core.bar import Bar
from .source import DataSource


class MemoryDataSource(DataSource):
    def __init__(self, bars: list[Bar]):
        self._bars = list(bars)
        self._index = 0

    def __iter__(self):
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
        seen: set[str] = set()
        for b in self._bars:
            seen.add(b.symbol)
        return list(seen)
