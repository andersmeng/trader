from pathlib import Path

import numpy as np

from ..core.bar import Bar
from ..core.order import Order
from ..strategy.base import Strategy
from ..ml.features import FeatureExtractor
from ..ml.model import TradingModel
from ..ml.labeler import get_pattern_levels, PatternLevels, PatternLabeler


class MLBreakoutStrategy(Strategy):
    def __init__(self, model_path: str | Path, confidence_threshold: float = 0.4,
                 lookback: int = 60):
        super().__init__()
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.feature_extractor = FeatureExtractor(n_bars=lookback)
        self.model = TradingModel()
        self.model.load(model_path)

        self._price_buffer: list[float] = []
        self._levels: PatternLevels | None = None
        self._entry_price: float = 0.0
        self._stop_loss: float = 0.0
        self._take_profit: float = 0.0
        self._in_position: bool = False

    def on_start(self):
        self._price_buffer.clear()

    def handle_bar(self, bar: Bar) -> Order | None:
        self.feature_extractor.update(bar)
        self._price_buffer.append(bar.close)
        if len(self._price_buffer) > 120:
            self._price_buffer.pop(0)

        if self._in_position:
            if bar.low <= self._stop_loss:
                self._in_position = False
                return self.sell(bar.symbol, self.get_position(bar.symbol))
            if bar.high >= self._take_profit:
                self._in_position = False
                return self.sell(bar.symbol, self.get_position(bar.symbol))
            return None

        if not self.feature_extractor.ready:
            return None

        features = self.feature_extractor.extract()
        if features.size == 0:
            return None

        prediction = self.model.predict(features)
        confidence = self.model.confidence(features)

        if prediction == 0 or confidence < self.confidence_threshold:
            return None

        prices = np.array(self._price_buffer, dtype=float)
        levels = get_pattern_levels(prices, lookback=min(60, len(prices)))

        if levels is None:
            return None

        self._levels = levels
        self._entry_price = levels.entry
        self._stop_loss = levels.stop_loss
        self._take_profit = levels.take_profit

        risk = (levels.entry - levels.stop_loss) / levels.entry
        reward = (levels.take_profit - levels.entry) / levels.entry

        qty = int(self.portfolio.cash * 0.95 / bar.close)
        if qty <= 0:
            return None

        self._in_position = True
        name = PatternLabeler.pattern_name(levels.pattern_type)
        msg = (f"  >>> {name} entry=${levels.entry:.2f} "
               f"sl=${levels.stop_loss:.2f} tp=${levels.take_profit:.2f}")
        if risk > 0:
            msg += f" rr={reward/risk:.2f}"
        print(msg)

        return self.buy(bar.symbol, qty)
