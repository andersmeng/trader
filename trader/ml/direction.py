import numpy as np
from sklearn.neural_network import MLPClassifier

from ..core.bar import Bar
from ..data.source import DataSource
from .features import FeatureExtractor


class DirectionModel:
    def __init__(self, n_features: int = 13, lookahead: int = 1):
        self.n_features = n_features
        self.lookahead = lookahead
        self._model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu", solver="adam",
            max_iter=500, random_state=42,
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20,
        )
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    def build_dataset(self, data_source: DataSource) -> tuple[np.ndarray, np.ndarray]:
        all_bars: list[Bar] = []
        for bar in data_source:
            all_bars.append(bar)
        data_source.reset()

        fe = FeatureExtractor()
        features, labels = [], []
        for i, bar in enumerate(all_bars):
            fe.update(bar)
            if not fe.ready:
                continue
            if i + self.lookahead >= len(all_bars):
                break
            next_close = all_bars[i + self.lookahead].close
            ret = (next_close - bar.close) / bar.close
            label = 1 if ret > 0 else 0
            feat = fe.extract()
            if feat.size > 0:
                features.append(feat)
                labels.append(label)

        return np.array(features), np.array(labels)

    def train(self, data_source: DataSource):
        X, y = self.build_dataset(data_source)
        if len(X) == 0:
            return {"status": "no_data", "samples": 0, "accuracy": 0.0}

        self._model.fit(X, y)
        self._trained = True

        accuracy = float(self._model.score(X, y))
        up_pct = float(y.mean()) * 100
        return {
            "status": "success",
            "samples": len(X),
            "accuracy": accuracy,
            "up_pct": up_pct,
        }

    def predict(self, features: np.ndarray) -> int:
        if not self._trained or features.size == 0:
            return 0
        return int(self._model.predict(features.reshape(1, -1))[0])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not self._trained or features.size == 0:
            return np.array([0.5, 0.5])
        return self._model.predict_proba(features.reshape(1, -1))[0]

    def confidence(self, features: np.ndarray) -> float:
        probs = self.predict_proba(features)
        return float(np.max(probs))

    def save(self, path: str):
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"model": self._model, "n_features": self.n_features}, f)

    def load(self, path: str):
        import pickle
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model = data["model"]
        self.n_features = data["n_features"]
        self._trained = True
