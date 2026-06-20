"""
General (cross-stock) model training.
Trains a single model on data from multiple stocks so it generalises
without per-stock retraining.
"""

import os

import numpy as np

from ..core.bar import Bar
from ..data.fetcher import fetch_bars
from ..data.memory_source import MemoryDataSource
from .features import FeatureExtractor
from .direction import DirectionModel
from .model import TradingModel
from .trainer import Trainer
from .labeler import PatternLabeler


def build_cross_stock_direction_dataset(
    symbols: list[str],
    start: str,
    end: str,
    lookahead: int = 1,
    max_samples_per_stock: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    all_features = []
    all_labels = []

    for sym in symbols:
        bars = fetch_bars(sym, start=start, end=end)
        if not bars or len(bars) < 61:
            print(f"  {sym}: insufficient data ({len(bars)} bars)")
            continue

        fe = FeatureExtractor()
        features = []
        labels = []

        for i in range(len(bars)):
            fe.update(bars[i])
            if not fe.ready or i + lookahead >= len(bars):
                continue
            next_close = bars[i + lookahead].close
            ret = (next_close - bars[i].close) / bars[i].close
            label = 1 if ret > 0 else 0
            feat = fe.extract()
            if feat.size > 0:
                features.append(feat)
                labels.append(label)

        if max_samples_per_stock > 0 and len(features) > max_samples_per_stock:
            idx = np.random.choice(len(features), max_samples_per_stock,
                                   replace=False)
            features = [features[i] for i in idx]
            labels = [labels[i] for i in idx]

        all_features.extend(features)
        all_labels.extend(labels)
        if features:
            print(f"  {sym}: {len(features)} samples "
                  f"({np.mean(labels):.0%} up)")

    if not all_features:
        return np.array([]).reshape(0, 13), np.array([])

    combined = list(zip(all_features, all_labels))
    np.random.shuffle(combined)
    all_features, all_labels = zip(*combined)

    return np.array(all_features), np.array(all_labels)


def train_general_direction_model(
    symbols: list[str],
    start: str,
    end: str,
    save_path: str = "/tmp/general_dir_model.pkl",
    **kwargs,
) -> dict:
    print(f"\nTraining general direction model on {len(symbols)} stocks...")
    X, y = build_cross_stock_direction_dataset(symbols, start, end, **kwargs)

    if len(X) == 0:
        print("  No data collected")
        return {"status": "no_data", "samples": 0}

    print(f"  Total samples: {len(X)}, up-ratio: {y.mean():.1%}")

    model = DirectionModel(n_features=13)
    model._model.fit(X, y)
    model._trained = True

    accuracy = float(model._model.score(X, y))
    print(f"  In-sample accuracy: {accuracy:.2%}")

    model.save(save_path)
    print(f"  Saved to {save_path}")

    return {
        "status": "success",
        "samples": len(X),
        "accuracy": accuracy,
        "up_pct": float(y.mean()) * 100,
        "path": save_path,
    }


def build_cross_stock_pattern_dataset(
    symbols: list[str],
    start: str,
    end: str,
    labeler_lookback: int = 40,
    feature_n_bars: int = 60,
    max_noise_ratio: float = 2.0,
    max_samples_per_stock: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    all_features = []
    all_labels = []

    for sym in symbols:
        bars = fetch_bars(sym, start=start, end=end)
        if not bars or len(bars) < max(feature_n_bars, labeler_lookback):
            print(f"  {sym}: insufficient data ({len(bars)} bars)")
            continue

        labeler = PatternLabeler(lookback=labeler_lookback)
        labels = labeler.label_bars(bars)

        fe = FeatureExtractor(n_bars=feature_n_bars)
        pattern_feats = {1: [], 2: []}
        noise_feats = []
        noise_labels = []

        for i, bar in enumerate(bars):
            fe.update(bar)
            if not fe.ready:
                continue
            feat = fe.extract()
            if feat.size == 0:
                continue
            if labels[i] == PatternLabeler.INVERSE_HS:
                pattern_feats[1].append(feat)
            elif labels[i] == PatternLabeler.CUP_BREAKOUT:
                pattern_feats[2].append(feat)
            else:
                noise_feats.append(feat)
                noise_labels.append(0)

        features = []
        label_list = []
        n_pattern = sum(len(v) for v in pattern_feats.values())

        for lv, feats in pattern_feats.items():
            for f in feats:
                features.append(f)
                label_list.append(lv)

        if n_pattern > 0 and noise_feats:
            n_noise = min(len(noise_feats),
                          int(n_pattern * max_noise_ratio))
            idx = np.random.choice(len(noise_feats), n_noise, replace=False)
            for i in idx:
                features.append(noise_feats[i])
                label_list.append(noise_labels[i])

        if max_samples_per_stock > 0 and len(features) > max_samples_per_stock:
            idx = np.random.choice(len(features), max_samples_per_stock,
                                   replace=False)
            features = [features[i] for i in idx]
            label_list = [label_list[i] for i in idx]

        all_features.extend(features)
        all_labels.extend(label_list)
        if features:
            dist = np.bincount(label_list, minlength=3)
            print(f"  {sym}: {len(features)} samples "
                  f"(pat {n_pattern}, noise {len(noise_feats) if n_pattern > 0 else 0})")

    if not all_features:
        return np.array([]).reshape(0, 13), np.array([])

    combined = list(zip(all_features, all_labels))
    np.random.shuffle(combined)
    all_features, all_labels = zip(*combined)

    return np.array(all_features), np.array(all_labels)


def train_general_pattern_model(
    symbols: list[str],
    start: str,
    end: str,
    save_path: str = "/tmp/general_pat_model.pkl",
    synthetic_bars: int = 4000,
    synthetic_density: float = 0.15,
    **kwargs,
) -> dict:
    print(f"\nTraining general pattern model...")

    from ..data.pattern_generator import PatternInjectedDataSource

    synth = PatternInjectedDataSource(
        symbol="SYNTH", bar_count=synthetic_bars,
        pattern_density=synthetic_density, volatility=0.012)

    if symbols:
        print(f"  Supplementing with real data from {len(symbols)} stocks...")
        X_real, y_real = build_cross_stock_pattern_dataset(
            symbols, start, end, **kwargs)
    else:
        X_real, y_real = None, None

    trainer = Trainer()
    X_synth, y_synth = trainer.build_dataset(synth)

    if X_real is not None and len(X_real) > 0:
        X = np.vstack([X_synth, X_real])
        y = np.concatenate([y_synth, y_real])
        combined = list(zip(X, y))
        np.random.shuffle(combined)
        X, y = zip(*combined)
        X = np.array(X)
        y = np.array(y)
    else:
        X, y = X_synth, y_synth

    if len(X) == 0:
        return {"status": "no_data", "samples": 0}

    print(f"  Total samples: {len(X)}")
    dist = np.bincount(y.astype(int), minlength=3)
    names = PatternLabeler.label_names()
    for i, c in enumerate(dist):
        print(f"    {names[i]}: {c}")

    model = TradingModel(n_features=13)
    model.train(X, y)
    accuracy = model.score(X, y)
    print(f"  In-sample accuracy: {accuracy:.2%}")

    model.save(save_path)
    print(f"  Saved to {save_path}")

    return {
        "status": "success",
        "samples": len(X),
        "accuracy": accuracy,
        "class_distribution": dist.tolist(),
        "path": save_path,
    }


def ensure_general_models(
    symbols: list[str] | None = None,
    years: int = 5,
    dir_path: str = "/tmp/general_dir_model.pkl",
    pat_path: str = "/tmp/general_pat_model.pkl",
    force: bool = False,
) -> tuple[str, str]:
    if symbols is None:
        from ..examples.run_real import DEFAULT_SYMBOLS
        symbols = DEFAULT_SYMBOLS

    start = f"{2026 - years}-01-01"
    end = "2026-06-19"

    if force or not os.path.exists(dir_path):
        train_general_direction_model(symbols, start, end,
                                      save_path=dir_path)
    else:
        print(f"  Using cached general direction model: {dir_path}")

    if force or not os.path.exists(pat_path):
        train_general_pattern_model(symbols, start, end,
                                    save_path=pat_path)
    else:
        print(f"  Using cached general pattern model: {pat_path}")

    return dir_path, pat_path
