from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .base import Prediction, extract_observation_features, align_feature_vector


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-9, None)


class SoftmaxDecoder:
    """Supervised multinomial logistic regression on observation feature vectors.

    This is a transparent baseline "temporal/structured observation" decoder:
    it consumes observation-derived features (rates, population/LFP summaries),
    not simulator internals.
    """

    name = "softmax_decoder"
    version = "0.1.0"

    def __init__(self, lr: float = 0.05, epochs: int = 400, l2: float = 0.01, seed: int = 42):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.labels: List[str] = []
        self.label_to_idx: Dict[str, int] = {}
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.loss_history: List[float] = []

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return (X - self.mean_) / self.std_

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        feats = [extract_observation_features(o) for o in observations]
        dim = max(len(f) for f in feats)
        X = np.stack([align_feature_vector(f, dim) for f in feats]).astype(np.float64)
        y_labels = list(labels)
        self.labels = sorted(list(set(y_labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int64)

        Xs = self._fit_scaler(X)
        n, d = Xs.shape
        k = len(self.labels)
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 0.01, size=(d, k))
        self.b = np.zeros((k,), dtype=np.float64)
        self.loss_history = []

        # one-hot
        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y] = 1.0

        for _ in range(self.epochs):
            logits = Xs @ self.W + self.b
            P = _softmax(logits)
            eps = 1e-9
            loss = -float(np.mean(np.sum(Y * np.log(P + eps), axis=1)))
            loss += 0.5 * self.l2 * float(np.sum(self.W * self.W))
            grad = (P - Y) / n
            grad_W = Xs.T @ grad + self.l2 * self.W
            grad_b = grad.mean(axis=0)
            self.W -= self.lr * grad_W
            self.b -= self.lr * grad_b
            self.loss_history.append(loss)

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if self.W is None or self.b is None or not self.labels:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        x = extract_observation_features(obs).astype(np.float64).reshape(1, -1)
        dim = self.W.shape[0]
        if x.shape[1] != dim:
            x = align_feature_vector(x.ravel(), dim).astype(np.float64).reshape(1, -1)
        xs = self._scale(x)
        logits = (xs @ self.W + self.b).ravel()
        probs_arr = _softmax(logits)
        probs = {label: float(probs_arr[i]) for label, i in self.label_to_idx.items()}
        pred = max(probs, key=probs.get)
        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=pred,
            confidence=float(probs[pred]),
            model_name=self.name,
            model_version=self.version,
            probabilities=probs,
            metadata={"logits": {k: float(v) for k, v in zip(self.labels, logits.tolist())}},
        )
