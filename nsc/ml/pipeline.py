from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import json

import numpy as np

from nsc.features.extraction import extract_features


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def generate_synthetic_labeled_windows(
    n_per_class: int = 60,
    sampling_rate_hz: int = 250,
    window_s: float = 2.0,
    n_channels: int = 4,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Generate a synthetic two-class dataset of EEG-like windows.

    Classes are SIMULATED SIGNAL PATTERNS, not mental states:
      class 0 ("simulated_low_alpha"): lower 10 Hz amplitude
      class 1 ("simulated_high_alpha"): higher 10 Hz amplitude

    Returns (X_windows, y, metadata). X_windows shape: (n_samples, n_channels, n_times).
    """
    rng = np.random.default_rng(seed)
    sr = int(sampling_rate_hz)
    n_times = int(round(window_s * sr))
    n_total = n_per_class * 2
    X = np.zeros((n_total, n_channels, n_times), dtype=np.float64)
    y = np.zeros((n_total,), dtype=np.int64)

    for idx in range(n_total):
        cls = 0 if idx < n_per_class else 1
        y[idx] = cls
        alpha_amp = 6.0 if cls == 0 else 20.0
        beta_amp = 8.0 if cls == 0 else 5.0
        for ch in range(n_channels):
            t = np.arange(n_times, dtype=np.float64) / sr
            phase = rng.uniform(0, 2 * np.pi)
            alpha = alpha_amp * np.sin(2 * np.pi * 10.0 * t + phase + ch * 0.2)
            beta = beta_amp * np.sin(2 * np.pi * 20.0 * t + phase / 2)
            theta = 5.0 * np.sin(2 * np.pi * 6.0 * t + ch * 0.1)
            noise = rng.normal(0.0, 3.0, size=n_times)
            X[idx, ch] = alpha + beta + theta + noise

    meta = {
        "dataset_type": "synthetic_generated",
        "label_definition": {
            "0": "simulated_low_alpha (synthetic pattern, NOT a mental state)",
            "1": "simulated_high_alpha (synthetic pattern, NOT a mental state)",
        },
        "n_per_class": n_per_class,
        "n_total": n_total,
        "sampling_rate_hz": sr,
        "window_s": window_s,
        "n_channels": n_channels,
        "n_times": n_times,
        "seed": seed,
        "disclaimer": "Synthetic demo dataset. Do not interpret as real EEG or cognitive-state decoding.",
    }
    return X, y, meta


def extract_feature_matrix(
    X_windows: np.ndarray,
    sampling_rate_hz: int,
    include_spectral: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Convert windows (n, channels, times) into a 2D feature matrix (n, features)."""
    rows = []
    feature_names: List[str] = []
    for i in range(X_windows.shape[0]):
        feats = extract_features(
            X_windows[i],
            sampling_rate_hz=sampling_rate_hz,
            channel_names=[f"ch{c}" for c in range(X_windows.shape[1])],
            include_spectral=include_spectral,
        )
        # Flatten per-channel features into a single vector (sorted keys for stability).
        flat: Dict[str, float] = {}
        for ch_feat in feats["features"]:
            ch_name = ch_feat["channel_name"]
            for k, v in ch_feat.items():
                if k in ("channel_index", "channel_name", "channel_type"):
                    continue
                if isinstance(v, (int, float)) and np.isfinite(float(v)):
                    flat[f"{ch_name}__{k}"] = float(v)
        if not feature_names:
            feature_names = sorted(flat.keys())
        rows.append([flat.get(name, 0.0) for name in feature_names])
    return np.asarray(rows, dtype=np.float64), feature_names


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42
) -> Dict[str, np.ndarray]:
    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in classes:
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_size)))
        if n_test >= len(idx):
            n_test = 1
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    train_idx = np.array(sorted(train_idx))
    test_idx = np.array(sorted(test_idx))
    return {
        "X_train": X[train_idx],
        "X_test": X[test_idx],
        "y_train": y[train_idx],
        "y_test": y[test_idx],
        "train_idx": train_idx,
        "test_idx": test_idx,
    }


class StandardScaler:
    def __init__(self):
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Scaler not fitted")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class NumpyLogisticRegression:
    """Tiny logistic regression (binary) with gradient descent. Auditable."""

    def __init__(self, lr: float = 0.1, epochs: int = 1000, l2: float = 0.01, seed: int = 42):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.loss_history_: List[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLogisticRegression":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.weights_ = rng.normal(0, 0.01, size=d)
        self.bias_ = 0.0
        self.loss_history_ = []
        y = y.astype(np.float64)
        for _ in range(self.epochs):
            z = X @ self.weights_ + self.bias_
            p = _sigmoid(z)
            # binary cross entropy + L2
            eps = 1e-9
            loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            loss += 0.5 * self.l2 * float(np.dot(self.weights_, self.weights_))
            err = p - y
            grad_w = (X.T @ err) / n + self.l2 * self.weights_
            grad_b = float(np.mean(err))
            self.weights_ -= self.lr * grad_w
            self.bias_ -= self.lr * grad_b
            self.loss_history_.append(float(loss))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model not fitted")
        return _sigmoid(X @ self.weights_ + self.bias_)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> List[List[int]]:
    labels = [0, 1]
    matrix = [[0, 0], [0, 0]]
    for yt, yp in zip(y_true.astype(int), y_pred.astype(int)):
        if yt in labels and yp in labels:
            matrix[yt][yp] += 1
    return matrix


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    acc = float((tp + tn) / max(1, len(y_true)))
    prec = float(tp / max(1, tp + fp))
    rec = float(tp / max(1, tp + fn))
    f1 = float(2 * prec * rec / max(1e-12, (prec + rec))) if (prec + rec) > 0 else 0.0
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": int(len(y_true)),
    }


def run_demo_pipeline(seed: int = 42) -> Dict[str, object]:
    """Run an end-to-end synthetic demo: generate -> features -> split -> train -> eval.

    The dataset labels are synthetic signal patterns, NOT mental states.
    """
    Xw, y, dataset_meta = generate_synthetic_labeled_windows(seed=seed)
    X, feature_names = extract_feature_matrix(Xw, sampling_rate_hz=dataset_meta["sampling_rate_hz"])
    split = train_test_split(X, y, test_size=0.25, seed=seed)

    scaler = StandardScaler().fit(split["X_train"])
    X_train = scaler.transform(split["X_train"])
    X_test = scaler.transform(split["X_test"])

    model = NumpyLogisticRegression(lr=0.1, epochs=800, l2=0.01, seed=seed)
    model.fit(X_train, split["y_train"])
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    # Majority baseline
    majority_class = int(np.round(np.mean(split["y_train"])))
    majority_pred = np.full_like(split["y_test"], majority_class)

    report = {
        "status": "ok",
        "model": {
            "type": "numpy_logistic_regression",
            "hyperparameters": {"lr": model.lr, "epochs": model.epochs, "l2": model.l2, "seed": model.seed},
            "n_features": int(X.shape[1]),
        },
        "dataset": dataset_meta,
        "split": {
            "strategy": "stratified_by_class",
            "test_size": 0.25,
            "seed": seed,
            "train_size": int(len(split["y_train"])),
            "test_size_n": int(len(split["y_test"])),
            "train_idx": split["train_idx"].tolist(),
            "test_idx": split["test_idx"].tolist(),
        },
        "feature_names": feature_names,
        "metrics": {
            "train": classification_metrics(split["y_train"], pred_train),
            "test": classification_metrics(split["y_test"], pred_test),
            "majority_baseline_test": classification_metrics(split["y_test"], majority_pred),
        },
        "confusion_matrix": {
            "labels": [0, 1],
            "test": confusion_matrix(split["y_test"], pred_test),
            "majority_baseline_test": confusion_matrix(split["y_test"], majority_pred),
        },
        "notes": [
            "Synthetic demo only. Labels are simulated signal patterns, not mental states.",
            "Scaler fit on training data only (no leakage).",
            "No real EEG was used.",
        ],
    }
    return report
