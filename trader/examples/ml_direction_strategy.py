from pathlib import Path

from ..core.bar import Bar
from ..core.order import Order
from ..strategy.base import Strategy
from ..ml.features import FeatureExtractor
from ..ml.direction import DirectionModel


class MLDirectionStrategy(Strategy):
    def __init__(self, model_path: str | Path, confidence_threshold: float = 0.55,
                 lookback: int = 60, regime_sma: int = 0):
        super().__init__()
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.feature_extractor = FeatureExtractor(n_bars=lookback)
        self.regime_sma = regime_sma
        self._model = DirectionModel()
        self._model.load(str(model_path))
        self._price_buffer: list[float] = []
        self._entry_price: float = 0.0

    def handle_bar(self, bar: Bar) -> Order | None:
        self.feature_extractor.update(bar)
        self._price_buffer.append(bar.close)
        if len(self._price_buffer) > 252:
            self._price_buffer.pop(0)

        if not self.feature_extractor.ready:
            return None

        pos = self.get_position(bar.symbol)
        features = self.feature_extractor.extract()
        if features.size == 0:
            return None

        pred = self._model.predict(features)
        conf = self._model.confidence(features)

        in_bull = True
        if self.regime_sma > 0 and len(self._price_buffer) >= self.regime_sma:
            sma = sum(self._price_buffer[-self.regime_sma:]) / self.regime_sma
            in_bull = bar.close > sma

        if pos > 0:
            if pred == 0 and conf >= self.confidence_threshold:
                return self.sell(bar.symbol, pos)
            return None

        if pred == 1 and conf >= self.confidence_threshold and in_bull:
            qty = int(self.portfolio.cash * 0.95 / bar.close)
            if qty > 0:
                return self.buy(bar.symbol, qty)

        return None
