import numpy as np

from ..core.bar import Bar


class FeatureExtractor:
    def __init__(self, n_bars: int = 60):
        self.n_bars = n_bars
        self._prices: list[float] = []
        self._volumes: list[float] = []
        self._highs: list[float] = []
        self._lows: list[float] = []

    def update(self, bar: Bar):
        self._prices.append(bar.close)
        self._volumes.append(bar.volume)
        self._highs.append(bar.high)
        self._lows.append(bar.low)

        if len(self._prices) > self.n_bars * 2:
            self._prices.pop(0)
            self._volumes.pop(0)
            self._highs.pop(0)
            self._lows.pop(0)

    @property
    def ready(self) -> bool:
        return len(self._prices) >= self.n_bars

    def reset(self):
        self._prices.clear()
        self._volumes.clear()
        self._highs.clear()
        self._lows.clear()

    def extract(self) -> np.ndarray:
        if not self.ready:
            return np.array([])

        p = np.array(self._prices[-self.n_bars:], dtype=float)
        v = np.array(self._volumes[-self.n_bars:], dtype=float)
        h = np.array(self._highs[-self.n_bars:], dtype=float)
        l = np.array(self._lows[-self.n_bars:], dtype=float)

        features = []

        ret_1 = (p[-1] / p[-2] - 1) if len(p) >= 2 else 0
        ret_3 = (p[-1] / p[-4] - 1) if len(p) >= 4 else 0
        ret_5 = (p[-1] / p[-6] - 1) if len(p) >= 6 else 0
        ret_10 = (p[-1] / p[-11] - 1) if len(p) >= 11 else 0
        ret_20 = (p[-1] / p[-21] - 1) if len(p) >= 21 else 0
        features.extend([ret_1, ret_3, ret_5, ret_10, ret_20])

        sma5 = np.mean(p[-5:]) if len(p) >= 5 else p[-1]
        sma10 = np.mean(p[-10:]) if len(p) >= 10 else p[-1]
        sma20 = np.mean(p) if len(p) >= 20 else np.mean(p)
        features.extend([p[-1] / sma5 - 1, sma5 / sma10 - 1, sma10 / sma20 - 1])

        returns = np.diff(p) / p[:-1]
        vol = np.std(returns[-10:]) if len(returns) >= 10 else 0.01
        features.append(vol)

        avg_vol = np.mean(v[-20:]) if len(v) >= 20 else np.mean(v)
        features.append(v[-1] / avg_vol if avg_vol > 0 else 1.0)

        recent_high = np.max(p[-10:])
        recent_low = np.min(p[-10:])
        range_ = recent_high - recent_low if recent_high != recent_low else 1
        features.append((p[-1] - recent_low) / range_)

        if len(p) >= 14:
            gains = [max(0, p[i] - p[i-1]) for i in range(-13, 0)]
            losses = [max(0, p[i-1] - p[i]) for i in range(-13, 0)]
            avg_gain = np.mean(gains) if gains else 0
            avg_loss = np.mean(losses) if losses else 0
            rsi = 50
            if avg_loss != 0:
                rs = avg_gain / avg_loss
                rsi = 100 - 100 / (1 + rs)
            features.append(rsi / 100)
        else:
            features.append(0.5)

        features.append((p[-1] - np.min(p)) / (np.max(p) - np.min(p) + 1e-8))

        return np.array(features, dtype=np.float32)

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "ret_1", "ret_3", "ret_5", "ret_10", "ret_20",
            "price_to_sma5", "sma5_to_sma10", "sma10_to_sma20",
            "volatility", "vol_ratio", "position_in_range", "rsi",
            "norm_pos"
        ]

    @property
    def n_features(self) -> int:
        return len(self.feature_names())
