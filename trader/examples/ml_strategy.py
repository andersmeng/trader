from pathlib import Path

from ..core.bar import Bar
from ..core.order import Order, OrderType
from ..core.portfolio import Portfolio
from ..strategy.base import Strategy
from ..ml.features import FeatureExtractor
from ..ml.model import TradingModel


class MLPatternStrategy(Strategy):
    def __init__(self, model_path: str | Path, confidence_threshold: float = 0.7,
                 take_profit_pct: float = 0.05, stop_loss_pct: float = 0.03,
                 lookback: int = 60):
        super().__init__()
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.take_profit_pct = take_profit_pct
        self.stop_loss_pct = stop_loss_pct
        self.feature_extractor = FeatureExtractor(n_bars=lookback)
        self.model = TradingModel()
        self.model.load(model_path)
        self._entry_prices: dict[str, float] = {}
    def handle_bar(self, bar: Bar) -> Order | None:
        self.feature_extractor.update(bar)

        if not self.feature_extractor.ready:
            return None

        features = self.feature_extractor.extract()
        if features.size == 0:
            return None

        pos = self.get_position(bar.symbol)
        current_price = bar.close

        if pos > 0:
            entry = self._entry_prices.get(bar.symbol, current_price)
            ret = (current_price - entry) / entry
            if ret >= self.take_profit_pct:
                return self.sell(bar.symbol, pos)
            if ret <= -self.stop_loss_pct:
                return self.sell(bar.symbol, pos)
            return None

        prediction = self.model.predict(features)
        confidence = self.model.confidence(features)

        if prediction > 0 and confidence >= self.confidence_threshold:
            qty = int(self.portfolio.cash * 0.95 / current_price)
            if qty > 0:
                self._entry_prices[bar.symbol] = current_price
                return self.buy(bar.symbol, qty)

        return None


def _pattern_name(label: int) -> str:
    return {
        0: "no_pattern",
        1: "inverse_head_shoulders",
        2: "cup_breakout",
    }.get(label, "unknown")
