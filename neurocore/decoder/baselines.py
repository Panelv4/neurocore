from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional
import numpy as np

from .base import Prediction, extract_observation_features, align_feature_vector


class RandomDecoder:
    name = "random"
    version = "0.1.0"

    def __init__(self, labels: List[str], seed: int = 0):
        self.labels = list(labels)
        self.rng = np.random.default_rng(seed)

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        # learns nothing; keeps label set
        if labels:
            self.labels = sorted(list(set(labels)))

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        label = str(self.rng.choice(self.labels))
        p = 1.0 / max(1, len(self.labels))
        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=label,
            confidence=p,
            model_name=self.name,
            model_version=self.version,
            probabilities={l: p for l in self.labels},
        )


class MajorityDecoder:
    name = "majority"
    version = "0.1.0"

    def __init__(self, labels: List[str]):
        self.labels = list(labels)
        self.majority = labels[0] if labels else "unknown"
        self.prior: Dict[str, float] = {}

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        if not labels:
            return
        c = Counter(labels)
        self.majority = c.most_common(1)[0][0]
        total = sum(c.values())
        self.labels = sorted(c.keys())
        self.prior = {k: v / total for k, v in c.items()}

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        conf = self.prior.get(self.majority, 1.0 / max(1, len(self.labels)))
        probs = {l: self.prior.get(l, 0.0) for l in self.labels} or {self.majority: 1.0}
        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=self.majority,
            confidence=float(conf),
            model_name=self.name,
            model_version=self.version,
            probabilities=probs,
        )


class RateCentroidDecoder:
    """Simple supervised baseline: nearest centroid over observation feature vectors."""

    name = "rate_centroid"
    version = "0.1.0"

    def __init__(self, feature_mode: str = "combined", feature_set: str = "neuron_index"):
        self.labels: List[str] = []
        self.centroids: Dict[str, np.ndarray] = {}
        self.feature_dim: Optional[int] = None
        self.feature_mode = feature_mode
        self.feature_set = feature_set

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        feats = [extract_observation_features(o, feature_mode=self.feature_mode, feature_set=self.feature_set) for o in observations]
        dim = max(len(f) for f in feats)
        self.feature_dim = dim
        X = np.stack([align_feature_vector(f, dim) for f in feats]).astype(np.float32)
        y = list(labels)
        self.labels = sorted(list(set(y)))
        self.centroids = {}
        for label in self.labels:
            idx = [i for i, yy in enumerate(y) if yy == label]
            self.centroids[label] = X[idx].mean(axis=0)

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        x = extract_observation_features(obs, feature_mode=self.feature_mode, feature_set=self.feature_set)
        if not self.centroids:
            return Prediction(str(obs.get("trial_id", "")), "unknown", 0.0, self.name, self.version)
        dim = self.feature_dim or len(next(iter(self.centroids.values())))
        x = align_feature_vector(x, dim)
        dists = {label: float(np.linalg.norm(x - align_feature_vector(c, dim))) for label, c in self.centroids.items()}
        # convert distances to softmax-like confidences
        labels = list(dists.keys())
        vals = np.array([-dists[l] for l in labels], dtype=np.float64)
        vals = vals - vals.max()
        exps = np.exp(vals)
        probs_arr = exps / exps.sum() if exps.sum() > 0 else np.ones_like(exps) / len(exps)
        probs = {l: float(p) for l, p in zip(labels, probs_arr)}
        pred = max(probs, key=probs.get)
        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=pred,
            confidence=probs[pred],
            model_name=self.name,
            model_version=self.version,
            probabilities=probs,
            metadata={"distances": dists, "feature_set": self.feature_set, "feature_mode": self.feature_mode},
        )
