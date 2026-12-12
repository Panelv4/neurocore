from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .base import (
    Prediction,
    extract_observation_features,
    align_feature_vector,
    extract_observation_sequence,
)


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

    def __init__(self, lr: float = 0.05, epochs: int = 400, l2: float = 0.01, seed: int = 42, feature_mode: str = "combined", feature_set: str = "neuron_index"):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.feature_mode = feature_mode
        self.feature_set = feature_set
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
        feats = [extract_observation_features(o, feature_mode=self.feature_mode, feature_set=self.feature_set) for o in observations]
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
        x = extract_observation_features(obs, feature_mode=self.feature_mode, feature_set=self.feature_set).astype(np.float64).reshape(1, -1)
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


class TemporalRNNDecoder:
    """Small vanilla RNN temporal decoder on observation sequences.

    This is a lightweight NumPy RNN (not a deep learning framework model).
    It consumes temporal sequences extracted from gateway observations only.
    The purpose is to compare a temporal model against static baselines under
    the same black-box constraints.
    """

    name = "temporal_rnn_decoder"
    version = "0.1.0"

    def __init__(
        self,
        hidden_size: int = 24,
        lr: float = 0.01,
        epochs: int = 250,
        l2: float = 0.001,
        seed: int = 42,
        max_steps: int = 96,
        feature_mode: str = "combined",
        feature_set: str = "neuron_index",
    ):
        self.hidden_size = hidden_size
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.max_steps = max_steps
        self.feature_mode = feature_mode
        self.feature_set = feature_set
        self.labels: List[str] = []
        self.label_to_idx: Dict[str, int] = {}
        self.Wxh: Optional[np.ndarray] = None
        self.Whh: Optional[np.ndarray] = None
        self.bh: Optional[np.ndarray] = None
        self.Why: Optional[np.ndarray] = None
        self.by: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.loss_history: List[float] = []

    def _seq(self, obs: Dict[str, Any]) -> np.ndarray:
        return extract_observation_sequence(obs, max_steps=self.max_steps, feature_mode=self.feature_mode, feature_set=self.feature_set)

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        # X: (N,T,C)
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_ = flat.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return (X - self.mean_) / self.std_

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        seqs = [self._seq(o) for o in observations]
        X = np.stack(seqs, axis=0).astype(np.float64)  # (N,T,C)
        X = self._fit_scaler(X)
        y_labels = list(labels)
        self.labels = sorted(list(set(y_labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int64)
        n, T, C = X.shape
        K = len(self.labels)
        H = self.hidden_size
        rng = np.random.default_rng(self.seed)
        # Xavier-ish small init
        self.Wxh = rng.normal(0, 0.1, size=(C, H))
        self.Whh = rng.normal(0, 0.1, size=(H, H))
        self.bh = np.zeros((H,), dtype=np.float64)
        self.Why = rng.normal(0, 0.1, size=(H, K))
        self.by = np.zeros((K,), dtype=np.float64)
        self.loss_history = []

        for _ in range(self.epochs):
            # full-batch BPTT (small n/T for prototype)
            hs = np.zeros((n, T + 1, H), dtype=np.float64)
            hs[:, 0, :] = 0.0
            for t in range(T):
                pre = X[:, t, :] @ self.Wxh + hs[:, t, :] @ self.Whh + self.bh
                hs[:, t + 1, :] = np.tanh(pre)
            logits = hs[:, T, :] @ self.Why + self.by
            probs = _softmax(logits)
            eps = 1e-9
            loss = -float(np.mean(np.log(probs[np.arange(n), y] + eps)))
            loss += 0.5 * self.l2 * float(np.sum(self.Wxh * self.Wxh) + np.sum(self.Whh * self.Whh) + np.sum(self.Why * self.Why))
            self.loss_history.append(loss)

            dlogits = probs.copy()
            dlogits[np.arange(n), y] -= 1.0
            dlogits /= n

            dWhy = hs[:, T, :].T @ dlogits + self.l2 * self.Why
            dby = dlogits.sum(axis=0)
            dh_next = dlogits @ self.Why.T  # (n,H)

            dWxh = np.zeros_like(self.Wxh)
            dWhh = np.zeros_like(self.Whh)
            dbh = np.zeros_like(self.bh)

            dh = dh_next
            for t in reversed(range(T)):
                h_t = hs[:, t + 1, :]
                dtanh = (1.0 - h_t * h_t) * dh  # (n,H)
                dbh += dtanh.sum(axis=0)
                dWxh += X[:, t, :].T @ dtanh
                dWhh += hs[:, t, :].T @ dtanh
                dh = dtanh @ self.Whh.T
                # no gradient flows to input X (fixed features)

            dWxh += self.l2 * self.Wxh
            dWhh += self.l2 * self.Whh

            # clip to keep small-model training stable
            for g in (dWxh, dWhh, dbh, dWhy, dby):
                np.clip(g, -5.0, 5.0, out=g)

            self.Wxh -= self.lr * dWxh
            self.Whh -= self.lr * dWhh
            self.bh -= self.lr * dbh
            self.Why -= self.lr * dWhy
            self.by -= self.lr * dby

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if self.Wxh is None or self.Whh is None or self.Why is None or self.bh is None or self.by is None or not self.labels:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        x = self._seq(obs).astype(np.float64)
        x = self._scale(x[None, :, :])[0]
        T, C = x.shape
        H = self.Whh.shape[0]
        h = np.zeros((H,), dtype=np.float64)
        for t in range(T):
            h = np.tanh(x[t, :] @ self.Wxh + h @ self.Whh + self.bh)
        logits = h @ self.Why + self.by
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
            metadata={"feature_mode": self.feature_mode, "feature_set": self.feature_set, "max_steps": self.max_steps, "hidden_size": self.hidden_size},
        )


class TemporalConvDecoder:
    """Small causal temporal-convolution decoder (TCN-lite) on observation sequences.

    Implemented in NumPy (no PyTorch dependency). Uses causal 1D convolutions
    with dilation and global average pooling, then a linear classifier.
    """

    name = "temporal_conv_decoder"
    version = "0.1.0"

    def __init__(
        self,
        channels: int = 16,
        kernel_size: int = 3,
        lr: float = 0.01,
        epochs: int = 250,
        l2: float = 0.001,
        seed: int = 42,
        max_steps: int = 96,
        feature_mode: str = "combined",
        feature_set: str = "neuron_index",
    ):
        self.channels = channels
        self.kernel_size = kernel_size
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.max_steps = max_steps
        self.feature_mode = feature_mode
        self.feature_set = feature_set
        self.labels: List[str] = []
        self.label_to_idx: Dict[str, int] = {}
        self.conv1_w: Optional[np.ndarray] = None  # (C_out, C_in, K)
        self.conv1_b: Optional[np.ndarray] = None
        self.conv2_w: Optional[np.ndarray] = None
        self.conv2_b: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self.loss_history: List[float] = []

    def _seq(self, obs: Dict[str, Any]) -> np.ndarray:
        return extract_observation_sequence(obs, max_steps=self.max_steps, feature_mode=self.feature_mode, feature_set=self.feature_set)

    def _fit_scaler(self, X: np.ndarray) -> np.ndarray:
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.std_ = flat.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        return (X - self.mean_) / self.std_

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            return X
        return (X - self.mean_) / self.std_

    def _causal_conv_forward(self, X: np.ndarray, W: np.ndarray, b: np.ndarray, dilation: int) -> np.ndarray:
        # X: (N,T,C_in), W: (C_out,C_in,K) -> (N,T,C_out)
        N, T, C_in = X.shape
        C_out, _, K = W.shape
        pad = (K - 1) * dilation
        Xp = np.pad(X, ((0, 0), (pad, 0), (0, 0)))
        out = np.zeros((N, T, C_out), dtype=np.float64)
        for k in range(K):
            idx = k * dilation
            # slice length T
            xk = Xp[:, idx:idx + T, :]  # (N,T,C_in)
            out += np.tensordot(xk, W[:, :, k], axes=([2], [1]))  # (N,T,C_out)
        out += b[None, None, :]
        return out

    def _causal_conv_backward(self, d_out: np.ndarray, X: np.ndarray, W: np.ndarray, dilation: int):
        # d_out: (N,T,C_out), X: (N,T,C_in), W: (C_out,C_in,K)
        N, T, C_in = X.shape
        C_out, _, K = W.shape
        pad = (K - 1) * dilation
        Xp = np.pad(X, ((0, 0), (pad, 0), (0, 0)))
        dW = np.zeros_like(W)
        db = d_out.sum(axis=(0, 1))
        dXp = np.zeros_like(Xp)
        for k in range(K):
            idx = k * dilation
            xk = Xp[:, idx:idx + T, :]
            # dW[c_out,c_in,k] += sum_{n,t} d_out[n,t,c_out] * xk[n,t,c_in]
            dW[:, :, k] += np.tensordot(d_out, xk, axes=([0, 1], [0, 1]))
            dXp[:, idx:idx + T, :] += np.tensordot(d_out, W[:, :, k], axes=([2], [0]))
        if pad > 0:
            dX = dXp[:, pad:, :]
        else:
            dX = dXp
        return dX, dW, db

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        seqs = [self._seq(o) for o in observations]
        X = np.stack(seqs, axis=0).astype(np.float64)  # (N,T,C)
        X = self._fit_scaler(X)
        y_labels = list(labels)
        self.labels = sorted(list(set(y_labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        y = np.array([self.label_to_idx[l] for l in y_labels], dtype=np.int64)
        N, T, C = X.shape
        Kc = len(self.labels)
        H = self.channels
        K = self.kernel_size
        rng = np.random.default_rng(self.seed)
        self.conv1_w = rng.normal(0, 0.1, size=(H, C, K))
        self.conv1_b = np.zeros((H,), dtype=np.float64)
        self.conv2_w = rng.normal(0, 0.1, size=(H, H, K))
        self.conv2_b = np.zeros((H,), dtype=np.float64)
        self.W = rng.normal(0, 0.1, size=(H, Kc))
        self.b = np.zeros((Kc,), dtype=np.float64)
        self.loss_history = []

        for _ in range(self.epochs):
            z1 = self._causal_conv_forward(X, self.conv1_w, self.conv1_b, dilation=1)
            a1 = np.maximum(z1, 0.0)
            z2 = self._causal_conv_forward(a1, self.conv2_w, self.conv2_b, dilation=2)
            a2 = np.maximum(z2, 0.0)
            pooled = a2.mean(axis=1)  # (N,H)
            logits = pooled @ self.W + self.b
            probs = _softmax(logits)
            eps = 1e-9
            loss = -float(np.mean(np.log(probs[np.arange(N), y] + eps)))
            loss += 0.5 * self.l2 * float(
                np.sum(self.conv1_w ** 2) + np.sum(self.conv2_w ** 2) + np.sum(self.W ** 2)
            )
            self.loss_history.append(loss)

            dlogits = probs.copy()
            dlogits[np.arange(N), y] -= 1.0
            dlogits /= N
            dW = pooled.T @ dlogits + self.l2 * self.W
            db = dlogits.sum(axis=0)
            dpooled = dlogits @ self.W.T  # (N,H)
            da2 = np.repeat(dpooled[:, None, :] / T, T, axis=1)
            dz2 = da2 * (z2 > 0)
            da1, dconv2_w, dconv2_b = self._causal_conv_backward(dz2, a1, self.conv2_w, dilation=2)
            dz1 = da1 * (z1 > 0)
            _, dconv1_w, dconv1_b = self._causal_conv_backward(dz1, X, self.conv1_w, dilation=1)

            dconv1_w += self.l2 * self.conv1_w
            dconv2_w += self.l2 * self.conv2_w

            for g in (dconv1_w, dconv1_b, dconv2_w, dconv2_b, dW, db):
                np.clip(g, -5.0, 5.0, out=g)

            self.conv1_w -= self.lr * dconv1_w
            self.conv1_b -= self.lr * dconv1_b
            self.conv2_w -= self.lr * dconv2_w
            self.conv2_b -= self.lr * dconv2_b
            self.W -= self.lr * dW
            self.b -= self.lr * db

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if any(v is None for v in (self.conv1_w, self.conv1_b, self.conv2_w, self.conv2_b, self.W, self.b)) or not self.labels:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        x = self._seq(obs).astype(np.float64)
        x = self._scale(x[None, :, :])
        z1 = self._causal_conv_forward(x, self.conv1_w, self.conv1_b, dilation=1)  # type: ignore[arg-type]
        a1 = np.maximum(z1, 0.0)
        z2 = self._causal_conv_forward(a1, self.conv2_w, self.conv2_b, dilation=2)  # type: ignore[arg-type]
        a2 = np.maximum(z2, 0.0)
        pooled = a2.mean(axis=1)
        logits = (pooled @ self.W + self.b).ravel()  # type: ignore[operator]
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
            metadata={"feature_mode": self.feature_mode, "feature_set": self.feature_set, "max_steps": self.max_steps, "channels": self.channels},
        )
