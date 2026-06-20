import numpy as np

from ..core.bar import Bar
from ..data.source import DataSource
from .features import FeatureExtractor
from .labeler import PatternLabeler
from .model import TradingModel


class Trainer:
    def __init__(self, feature_extractor: FeatureExtractor | None = None,
                 labeler: PatternLabeler | None = None):
        self.feature_extractor = feature_extractor or FeatureExtractor()
        self.labeler = labeler or PatternLabeler()
        self.model = TradingModel(n_features=self.feature_extractor.n_features)

    def build_dataset(self, data_source: DataSource,
                      max_noise_ratio: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
        all_bars: list[Bar] = []
        for bar in data_source:
            all_bars.append(bar)
        data_source.reset()

        labels = self.labeler.label_bars(all_bars)

        pattern_features = {1: [], 2: []}
        noise_features = []
        noise_labels = []

        self.feature_extractor.reset()
        for i, bar in enumerate(all_bars):
            self.feature_extractor.update(bar)
            if not self.feature_extractor.ready:
                continue
            feat = self.feature_extractor.extract()
            if feat.size == 0:
                continue
            if labels[i] == PatternLabeler.INVERSE_HS:
                pattern_features[1].append(feat)
            elif labels[i] == PatternLabeler.CUP_BREAKOUT:
                pattern_features[2].append(feat)
            else:
                noise_features.append(feat)
                noise_labels.append(0)

        features_list: list[np.ndarray] = []
        label_list: list[int] = []

        n_ihs = len(pattern_features[1])
        n_cup = len(pattern_features[2])
        n_pattern = n_ihs + n_cup

        for label_val, feats in pattern_features.items():
            for f in feats:
                features_list.append(f)
                label_list.append(label_val)

        if n_pattern > 0 and len(noise_features) > 0:
            n_noise = min(len(noise_features), int(n_pattern * max_noise_ratio))
            indices = np.random.choice(len(noise_features), n_noise, replace=False)
            for idx in indices:
                features_list.append(noise_features[idx])
                label_list.append(noise_labels[idx])

        if not features_list:
            return np.array([]).reshape(0, self.feature_extractor.n_features), np.array([])

        combined = list(zip(features_list, label_list))
        np.random.shuffle(combined)
        features_list, label_list = zip(*combined) if combined else ([], [])

        return np.array(features_list), np.array(label_list)

    def train(self, data_source: DataSource, **kwargs) -> dict:
        X, y = self.build_dataset(data_source, **kwargs)

        if len(X) == 0:
            return {"status": "no_data", "samples": 0, "accuracy": 0.0}

        class_counts = np.bincount(y.astype(int))
        print(f"Training samples: {len(X)}")
        for i, c in enumerate(class_counts):
            name = PatternLabeler.label_names()[i] if i < len(PatternLabeler.label_names()) else f"class_{i}"
            print(f"  {name}: {c}")

        self.model.train(X, y)
        accuracy = self.model.score(X, y)

        return {
            "status": "success",
            "samples": len(X),
            "accuracy": accuracy,
            "class_distribution": class_counts.tolist(),
        }
