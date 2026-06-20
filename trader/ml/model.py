import pickle
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier


class TradingModel:
    def __init__(self, n_features: int = 13):
        self.n_features = n_features
        self._model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            verbose=False,
        )
        self._trained = False

    @property
    def is_trained(self) -> bool:
        return self._trained

    def train(self, X: np.ndarray, y: np.ndarray):
        self._model.fit(X, y)
        self._trained = True

    def predict(self, features: np.ndarray) -> int:
        if not self._trained or features.size == 0:
            return 0
        X = features.reshape(1, -1)
        return int(self._model.predict(X)[0])

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if not self._trained or features.size == 0:
            return np.array([1.0, 0.0, 0.0])
        X = features.reshape(1, -1)
        return self._model.predict_proba(X)[0]

    def confidence(self, features: np.ndarray) -> float:
        probs = self.predict_proba(features)
        return float(np.max(probs))

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self._model, "n_features": self.n_features}, f)

    def load(self, path: str | Path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model = data["model"]
        self.n_features = data["n_features"]
        self._trained = True

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        if not self._trained:
            return 0.0
        return float(self._model.score(X, y))
