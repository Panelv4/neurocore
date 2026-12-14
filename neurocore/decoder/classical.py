from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .base import Prediction, extract_observation_features, align_feature_vector


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.clip(e.sum(axis=-1, keepdims=True), 1e-9, None)


class MLPDecoder:
    """Small 1-hidden-layer MLP on observation feature vectors (NumPy)."""

    name = "mlp_decoder"
    version = "0.1.0"

    def __init__(self, hidden_size: int = 32, lr: float = 0.01, epochs: int = 400, l2: float = 0.001, seed: int = 42, feature_mode: str = "combined", feature_set: str = "neuron_index"):
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.feature_mode = feature_mode
        self.feature_set = feature_set
        self.labels: List[str] = []
        self.label_to_idx: Dict[str, int] = {}
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.mean_ = self.std_ = None
        self.loss_history: List[float] = []

    def _fit_scaler(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return (X - self.mean_) / self.std_

    def _scale(self, X):
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        feats = [extract_observation_features(o, feature_mode=self.feature_mode, feature_set=self.feature_set) for o in observations]
        dim = max(len(f) for f in feats)
        X = np.stack([align_feature_vector(f, dim) for f in feats]).astype(np.float64)
        X = self._fit_scaler(X)
        y_labels = list(labels)
        self.labels = sorted(list(set(y_labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int64)
        n, d = X.shape
        k = len(self.labels)
        h = self.hidden_size
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, 0.1, size=(d, h))
        self.b1 = np.zeros((h,), dtype=np.float64)
        self.W2 = rng.normal(0, 0.1, size=(h, k))
        self.b2 = np.zeros((k,), dtype=np.float64)
        self.loss_history = []
        Y = np.zeros((n, k), dtype=np.float64)
        Y[np.arange(n), y] = 1.0
        for _ in range(self.epochs):
            z1 = X @ self.W1 + self.b1
            a1 = np.tanh(z1)
            logits = a1 @ self.W2 + self.b2
            probs = _softmax(logits)
            eps = 1e-9
            loss = -float(np.mean(np.sum(Y * np.log(probs + eps), axis=1)))
            loss += 0.5 * self.l2 * float(np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))
            self.loss_history.append(loss)
            dlogits = (probs - Y) / n
            dW2 = a1.T @ dlogits + self.l2 * self.W2
            db2 = dlogits.sum(axis=0)
            da1 = dlogits @ self.W2.T
            dz1 = da1 * (1.0 - a1 ** 2)
            dW1 = X.T @ dz1 + self.l2 * self.W1
            db1 = dz1.sum(axis=0)
            for g in (dW1, db1, dW2, db2):
                np.clip(g, -5.0, 5.0, out=g)
            self.W1 -= self.lr * dW1
            self.b1 -= self.lr * db1
            self.W2 -= self.lr * dW2
            self.b2 -= self.lr * db2

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if self.W1 is None or self.W2 is None or not self.labels:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        x = extract_observation_features(obs, feature_mode=self.feature_mode, feature_set=self.feature_set).astype(np.float64).reshape(1, -1)
        dim = self.W1.shape[0]
        if x.shape[1] != dim:
            x = align_feature_vector(x.ravel(), dim).astype(np.float64).reshape(1, -1)
        x = self._scale(x)
        a1 = np.tanh(x @ self.W1 + self.b1)
        logits = (a1 @ self.W2 + self.b2).ravel()
        probs_arr = _softmax(logits)
        probs = {label: float(probs_arr[i]) for label, i in self.label_to_idx.items()}
        pred = max(probs, key=probs.get)
        return Prediction(str(obs.get("trial_id", "")), pred, float(probs[pred]), self.name, self.version, probs, {"hidden_size": self.hidden_size})


class ReservoirDecoder:
    """Simple reservoir computing decoder (fixed random reservoir + linear readout).

    Temporal reservoir state is driven by observation sequence; readout is trained
    by ridge regression / gradient descent. This is a small NumPy implementation.
    """

    name = "reservoir_decoder"
    version = "0.1.0"

    def __init__(self, reservoir_size: int = 64, spectral_scale: float = 0.9, lr: float = 0.05, epochs: int = 300, l2: float = 0.01, seed: int = 42, max_steps: int = 64, feature_mode: str = "combined", feature_set: str = "neuron_index"):
        self.reservoir_size = reservoir_size
        self.spectral_scale = spectral_scale
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.max_steps = max_steps
        self.feature_mode = feature_mode
        self.feature_set = feature_set
        self.labels: List[str] = []
        self.label_to_idx: Dict[str, int] = {}
        self.Win = self.Wres = self.Wout = self.bout = None
        self.mean_ = self.std_ = None
        self.loss_history: List[float] = []

    def _seq(self, obs):
        from .base import extract_observation_sequence
        return extract_observation_sequence(obs, max_steps=self.max_steps, feature_mode=self.feature_mode, feature_set=self.feature_set)

    def _fit_scaler(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_ = flat.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return (X - self.mean_) / self.std_

    def _scale(self, X):
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def _reservoir_states(self, X):
        # X: (N,T,C)
        N, T, C = X.shape
        R = self.reservoir_size
        states = np.zeros((N, R), dtype=np.float64)
        for t in range(T):
            states = np.tanh(X[:, t, :] @ self.Win + states @ self.Wres)
        return states

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        seqs = [self._seq(o) for o in observations]
        X = np.stack(seqs, axis=0).astype(np.float64)
        X = self._fit_scaler(X)
        y_labels = list(labels)
        self.labels = sorted(list(set(y_labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int64)
        N, T, C = X.shape
        K = len(self.labels)
        R = self.reservoir_size
        rng = np.random.default_rng(self.seed)
        self.Win = rng.normal(0, 0.2, size=(C, R))
        Wres = rng.normal(0, 0.2, size=(R, R))
        # scale spectral radius approximately
        eig = np.max(np.abs(np.linalg.eigvals(Wres)))
        self.Wres = Wres * (self.spectral_scale / max(eig, 1e-6))
        # fixed reservoir, train readout
        H = self._reservoir_states(X)
        self.Wout = rng.normal(0, 0.01, size=(R, K))
        self.bout = np.zeros((K,), dtype=np.float64)
        Y = np.zeros((N, K), dtype=np.float64)
        Y[np.arange(N), y] = 1.0
        self.loss_history = []
        for _ in range(self.epochs):
            logits = H @ self.Wout + self.bout
            probs = _softmax(logits)
            eps = 1e-9
            loss = -float(np.mean(np.sum(Y * np.log(probs + eps), axis=1)))
            loss += 0.5 * self.l2 * float(np.sum(self.Wout ** 2))
            self.loss_history.append(loss)
            grad = (probs - Y) / N
            dW = H.T @ grad + self.l2 * self.Wout
            db = grad.sum(axis=0)
            np.clip(dW, -5, 5, out=dW)
            np.clip(db, -5, 5, out=db)
            self.Wout -= self.lr * dW
            self.bout -= self.lr * db

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if self.Win is None or self.Wres is None or self.Wout is None or not self.labels:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        x = self._seq(obs).astype(np.float64)
        x = self._scale(x[None, :, :])
        h = self._reservoir_states(x)[0]
        logits = h @ self.Wout + self.bout
        probs_arr = _softmax(logits)
        probs = {label: float(probs_arr[i]) for label, i in self.label_to_idx.items()}
        pred = max(probs, key=probs.get)
        return Prediction(str(obs.get("trial_id", "")), pred, float(probs[pred]), self.name, self.version, probs, {"reservoir_size": self.reservoir_size})