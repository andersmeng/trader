from dataclasses import dataclass

import numpy as np

from ..core.bar import Bar


def _find_local_extrema(prices: np.ndarray, order: int = 2):
    highs = []
    lows = []
    for i in range(order, len(prices) - order):
        if all(prices[i] >= prices[i - j] for j in range(1, order + 1)) and \
           all(prices[i] >= prices[i + j] for j in range(1, order + 1)):
            highs.append(i)
        if all(prices[i] <= prices[i - j] for j in range(1, order + 1)) and \
           all(prices[i] <= prices[i + j] for j in range(1, order + 1)):
            lows.append(i)
    return highs, lows


def _detect_inverse_head_shoulders(prices: np.ndarray, window: int = 40):
    if len(prices) < window:
        return False

    sub = prices[-window:]
    highs, lows = _find_local_extrema(sub, order=2)

    if len(lows) < 3:
        return False

    for i in range(len(lows) - 2):
        ls = lows[i]
        head = lows[i + 1]
        rs = lows[i + 2]

        left_val = sub[ls]
        head_val = sub[head]
        right_val = sub[rs]

        if head_val >= left_val or head_val >= right_val:
            continue

        shoulder_diff = abs(left_val - right_val) / max(left_val, right_val)
        if shoulder_diff > 0.05:
            continue

        left_peak = max(sub[max(0, ls - 3):ls + 3]) if ls > 0 else sub[ls]
        right_peak = max(sub[max(0, rs - 3):rs + 3]) if rs < len(sub) - 1 else sub[rs]

        for j in range(ls, head):
            pk = max(sub[max(0, j - 2):j + 3]) if j > 0 else sub[j]
            if pk > left_peak:
                left_peak = pk
        for j in range(head, rs):
            pk = max(sub[max(0, j - 2):j + 3]) if j < len(sub) - 1 else sub[j]
            if pk > right_peak:
                right_peak = pk

        neckline = min(left_peak, right_peak)

        for k in range(rs, min(rs + 5, len(sub))):
            if sub[k] > neckline:
                return True

    return False


def _detect_cup_breakout(prices: np.ndarray, window: int = 40):
    if len(prices) < window:
        return False

    sub = prices[-window:]

    left_rim = sub[0]
    trough_idx = np.argmin(sub[1:]) + 1
    trough = sub[trough_idx]

    cup_depth = (left_rim - trough) / left_rim
    if cup_depth < 0.05 or cup_depth > 0.5:
        return False

    right_side = sub[trough_idx:]
    if len(right_side) < 5:
        return False

    recovery = (right_side[-1] - trough) / trough
    if recovery < cup_depth * 0.7:
        return False

    rim = left_rim
    if sub[-1] > rim:
        vol_idx = min(5, len(sub) - 1)
        avg_breakout = np.mean(sub[-vol_idx:])
        if avg_breakout > rim:
            return True

    return False


@dataclass
class PatternLevels:
    pattern_type: int
    entry: float
    stop_loss: float
    take_profit: float


def _find_ihs_levels(prices: np.ndarray, window: int = 40) -> PatternLevels | None:
    if len(prices) < window:
        return None

    sub = prices[-window:]
    highs, lows = _find_local_extrema(sub, order=2)

    if len(lows) < 3:
        return None

    for i in range(len(lows) - 2):
        ls = lows[i]
        head = lows[i + 1]
        rs = lows[i + 2]

        left_val = sub[ls]
        head_val = sub[head]
        right_val = sub[rs]

        if head_val >= left_val or head_val >= right_val:
            continue

        shoulder_diff = abs(left_val - right_val) / max(left_val, right_val)
        if shoulder_diff > 0.05:
            continue

        left_peak = max(sub[max(0, ls - 3):ls + 3]) if ls > 0 else sub[ls]
        right_peak = max(sub[max(0, rs - 3):rs + 3]) if rs < len(sub) - 1 else sub[rs]

        for j in range(ls, head):
            pk = max(sub[max(0, j - 2):j + 3]) if j > 0 else sub[j]
            if pk > left_peak:
                left_peak = pk
        for j in range(head, rs):
            pk = max(sub[max(0, j - 2):j + 3]) if j < len(sub) - 1 else sub[j]
            if pk > right_peak:
                right_peak = pk

        neckline = min(left_peak, right_peak)

        breakout = False
        for k in range(rs, min(rs + 5, len(sub))):
            if sub[k] > neckline:
                breakout = True
                break

        if not breakout:
            continue

        head_trough = sub[head]
        pattern_height = neckline - head_trough

        entry_price = neckline * 1.002
        stop_loss = head_trough * 0.98
        take_profit = neckline + pattern_height

        return PatternLevels(
            pattern_type=PatternLabeler.INVERSE_HS,
            entry=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

    return None


def _find_cup_levels(prices: np.ndarray, window: int = 40) -> PatternLevels | None:
    if len(prices) < window:
        return None

    sub = prices[-window:]

    left_rim = sub[0]
    trough_idx = np.argmin(sub[1:]) + 1
    trough = sub[trough_idx]

    cup_depth = (left_rim - trough) / left_rim
    if cup_depth < 0.05 or cup_depth > 0.5:
        return None

    right_side = sub[trough_idx:]
    if len(right_side) < 5:
        return None

    recovery = (right_side[-1] - trough) / trough
    if recovery < cup_depth * 0.7:
        return None

    rim = left_rim
    if sub[-1] <= rim:
        return None

    vol_idx = min(5, len(sub) - 1)
    avg_breakout = np.mean(sub[-vol_idx:])
    if avg_breakout <= rim:
        return None

    depth = rim - trough
    entry_price = rim * 1.002
    stop_loss = trough * 0.98
    take_profit = rim + depth

    return PatternLevels(
        pattern_type=PatternLabeler.CUP_BREAKOUT,
        entry=entry_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def get_pattern_levels(prices: np.ndarray, lookback: int = 40) -> PatternLevels | None:
    result = _find_cup_levels(prices, lookback)
    if result:
        return result
    result = _find_ihs_levels(prices, lookback)
    if result:
        return result
    return None


class PatternLabeler:
    INVERSE_HS = 1
    CUP_BREAKOUT = 2
    NO_PATTERN = 0

    def __init__(self, lookback: int = 40):
        self.lookback = lookback
        self._prices: list[float] = []

    def update(self, bar: Bar):
        self._prices.append(bar.close)
        if len(self._prices) > self.lookback * 3:
            del self._prices[:len(self._prices) - self.lookback * 3]

    @property
    def ready(self) -> bool:
        return len(self._prices) >= self.lookback

    def label_current(self) -> int:
        if not self.ready:
            return self.NO_PATTERN

        prices = np.array(self._prices, dtype=float)

        if np.any(np.isnan(prices)) or np.any(np.isinf(prices)):
            return self.NO_PATTERN

        try:
            if _detect_cup_breakout(prices, min(self.lookback, len(prices))):
                return self.CUP_BREAKOUT
        except Exception:
            pass

        try:
            if _detect_inverse_head_shoulders(prices, min(self.lookback, len(prices))):
                return self.INVERSE_HS
        except Exception:
            pass

        return self.NO_PATTERN

    def label_bars(self, bars: list[Bar]) -> np.ndarray:
        self._prices.clear()
        labels = np.zeros(len(bars), dtype=int)

        for i, bar in enumerate(bars):
            self._prices.append(bar.close)
            if len(self._prices) > self.lookback * 3:
                del self._prices[:len(self._prices) - self.lookback * 3]
            if len(self._prices) >= self.lookback:
                labels[i] = self.label_current()

        return labels

    def get_current_levels(self) -> PatternLevels | None:
        if not self.ready:
            return None
        prices = np.array(self._prices, dtype=float)
        return get_pattern_levels(prices, self.lookback)

    @staticmethod
    def pattern_name(label: int) -> str:
        return {
            PatternLabeler.NO_PATTERN: "no_pattern",
            PatternLabeler.INVERSE_HS: "inverse_head_shoulders",
            PatternLabeler.CUP_BREAKOUT: "cup_breakout",
        }.get(label, "unknown")

    @staticmethod
    def label_names() -> list[str]:
        return ["no_pattern", "inverse_head_shoulders", "cup_breakout"]
