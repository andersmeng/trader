import random
from datetime import datetime, timedelta

import numpy as np

from ..core.bar import Bar


class PatternInjectedDataSource:
    def __init__(self, symbol: str = "PTRN", bar_count: int = 3000,
                 pattern_density: float = 0.15, volatility: float = 0.015,
                 start_time: datetime | None = None):
        self.symbol = symbol
        self.bar_count = bar_count
        self.pattern_density = pattern_density
        self.volatility = volatility
        self.start_time = start_time or datetime.now()
        self._bars: list[Bar] = []
        self._index = 0
        self._generate()

    def _generate(self):
        prices = [100.0]
        t = self.start_time

        for i in range(self.bar_count):
            ret = random.gauss(0, self.volatility)
            prices.append(prices[-1] * (1 + ret))

        prices = np.array(prices[1:])
        n = len(prices)

        if self.pattern_density > 0:
            n_patterns = max(3, int(n * self.pattern_density / 3))

            for _ in range(n_patterns):
                start = random.randint(20, n - 60)
                self._inject_cup_breakout(prices, start)

            for _ in range(n_patterns):
                start = random.randint(20, n - 60)
                self._inject_ihs(prices, start)

        prices = np.maximum(prices, 1.0)

        for i in range(n):
            open_p = prices[i]
            close_p = prices[i]
            high_p = open_p * (1 + abs(random.gauss(0, self.volatility * 0.3)))
            low_p = open_p * (1 - abs(random.gauss(0, self.volatility * 0.3)))
            volume = random.randint(500, 10000)

            self._bars.append(Bar(
                symbol=self.symbol, timestamp=t,
                open=float(open_p), high=float(high_p),
                low=float(low_p), close=float(close_p),
                volume=float(volume),
            ))
            t += timedelta(hours=1)

    def _inject_cup_breakout(self, prices: np.ndarray, start: int):
        if start + 25 >= len(prices):
            return
        base = prices[start]
        depth = 0.08 + random.random() * 0.12
        trough = base * (1 - depth)
        cup_len = random.randint(15, 25)
        rim = base

        for i in range(cup_len // 2):
            if start + i < len(prices):
                progress = (i + 1) / (cup_len / 2)
                prices[start + i] = base - (base - trough) * progress

        for i in range(cup_len // 2, cup_len):
            if start + i < len(prices):
                progress = (i - cup_len // 2 + 1) / (cup_len / 2)
                prices[start + i] = trough + (rim - trough) * progress

        if start + cup_len + 3 < len(prices):
            for i in range(3):
                prices[start + cup_len + i] = rim * (1 + (i + 1) * 0.02)

    def _inject_ihs(self, prices: np.ndarray, start: int):
        if start + 35 >= len(prices):
            return
        base = prices[start]
        shoulder_depth = 0.05 + random.random() * 0.08
        head_depth = 0.12 + random.random() * 0.10

        ls_trough = base * (1 - shoulder_depth)
        head_trough = base * (1 - head_depth)
        rs_trough = base * (1 - shoulder_depth * (0.8 + random.random() * 0.4))

        neckline = base * (1 - 0.02)

        segment_len = 8
        for i in range(segment_len):
            if start + i < len(prices):
                progress = (i + 1) / segment_len
                prices[start + i] = base - (base - ls_trough) * progress

        for i in range(segment_len):
            idx = start + segment_len + i
            if idx < len(prices):
                progress = (i + 1) / segment_len
                prices[idx] = ls_trough + (neckline - ls_trough) * progress

        for i in range(segment_len):
            idx = start + 2 * segment_len + i
            if idx < len(prices):
                progress = (i + 1) / segment_len
                prices[idx] = neckline - (neckline - head_trough) * progress

        for i in range(segment_len):
            idx = start + 3 * segment_len + i
            if idx < len(prices):
                progress = (i + 1) / segment_len
                prices[idx] = head_trough + (neckline - head_trough) * progress

        for i in range(segment_len):
            idx = start + 4 * segment_len + i
            if idx < len(prices):
                progress = (i + 1) / segment_len
                prices[idx] = neckline - (neckline - rs_trough) * progress

        breakout_idx = start + 5 * segment_len
        if breakout_idx < len(prices):
            for i in range(3):
                idx = breakout_idx + i
                if idx < len(prices):
                    prices[idx] = neckline * (1.02 + i * 0.01)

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
        return [self.symbol]
