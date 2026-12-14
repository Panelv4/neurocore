from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from .base import Prediction, extract_observation_features, align_feature_vector


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z)
    e = np.exp(z)
    return e / np.clip(e.sum(), 1e-9, None)


class RewardModulatedDecoder:
    """Online reward-modulated decoder (three-factor style at readout level).

    This is NOT biological synaptic STDP inside the simulator. It is a decoder-side
    reward-modulated associative learning rule:
      - prediction uses observation features (no hidden simulator state)
      - after prediction, an eligibility trace captures (feature x chosen-action) correlation
      - when reward arrives, weights are updated: W += lr * reward * eligibility

    Positive reward strengthens the association; negative reward weakens it.
    This satisfies the required feedback loop and is compared against supervised baselines.
    """

    name = "reward_modulated_decoder"
    version = "0.1.0"

    def __init__(self, labels: List[str], lr: float = 0.01, seed: int = 42, feature_mode: str = "combined", feature_set: str = "neuron_index"):
        self.labels = sorted(list(set(labels)))
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        self.lr = lr
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.feature_mode = feature_mode
        self.feature_set = feature_set
        self.W: Optional[np.ndarray] = None  # (d, k)
        self.b: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None
        self._last_x: Optional[np.ndarray] = None
        self._last_probs: Optional[np.ndarray] = None
        self._last_pred_idx: Optional[int] = None
        self._pending = False
        self.updates: int = 0

    def _ensure_init(self, d: int) -> None:
        if self.W is None:
            self.W = self.rng.normal(0, 0.01, size=(d, len(self.labels)))
            self.b = np.zeros((len(self.labels),), dtype=np.float64)
            self.mean_ = np.zeros((d,), dtype=np.float64)
            self.std_ = np.ones((d,), dtype=np.float64)

    def _scale(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.std_ is not None
        return (x - self.mean_) / np.where(self.std_ < 1e-6, 1.0, self.std_)

    def observe_for_scaling(self, observations: List[Dict[str, Any]]) -> None:
        """Optional: initialize feature scaling from unlabeled observations (no labels)."""
        if not observations:
            return
        feats = [extract_observation_features(o, feature_mode=self.feature_mode, feature_set=self.feature_set) for o in observations]
        dim = max(len(f) for f in feats)
        X = np.stack([align_feature_vector(f, dim) for f in feats]).astype(np.float64)
        self._ensure_init(X.shape[1])
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        x = extract_observation_features(obs, feature_mode=self.feature_mode, feature_set=self.feature_set).astype(np.float64)
        if self.W is not None:
            x = align_feature_vector(x, self.W.shape[0]).astype(np.float64)
        self._ensure_init(len(x))
        xs = self._scale(x)
        logits = xs @ self.W + self.b  # type: ignore[operator]
        probs_arr = _softmax(logits)
        # epsilon-greedy exploration for learning
        if self.rng.random() < 0.05:
            pred_idx = int(self.rng.integers(0, len(self.labels)))
        else:
            pred_idx = int(np.argmax(probs_arr))
        pred = self.labels[pred_idx]
        probs = {label: float(probs_arr[i]) for label, i in self.label_to_idx.items()}

        # store eligibility context
        self._last_x = xs
        self._last_probs = probs_arr
        self._last_pred_idx = pred_idx
        self._pending = True

        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=pred,
            confidence=float(probs_arr[pred_idx]),
            model_name=self.name,
            model_version=self.version,
            probabilities=probs,
            metadata={"learning": "reward_modulated", "pending_feedback": True},
        )

    def apply_feedback(self, correct_label: str, reward: float) -> None:
        """Apply reward feedback after a prediction.

        reward: positive for correct, negative for incorrect (configurable).
        """
        if not self._pending or self._last_x is None or self._last_probs is None or self._last_pred_idx is None:
            return
        if correct_label not in self.label_to_idx:
            return
        self._ensure_init(len(self._last_x))
        x = self._last_x
        k = len(self.labels)
        y_idx = self.label_to_idx[correct_label]
        pred_idx = self._last_pred_idx

        # Three-factor style update:
        # eligibility for chosen action (policy-gradient-like / reward-modulated perceptron)
        # If reward positive: move toward chosen action when correct / reinforce chosen.
        # If reward negative: move away from chosen action.
        action_onehot = np.zeros(k, dtype=np.float64)
        action_onehot[pred_idx] = 1.0
        baseline = self._last_probs
        eligibility = action_onehot - baseline  # (k,)

        # reward modulation
        grad_W = np.outer(x, eligibility) * float(reward)
        grad_b = eligibility * float(reward)

        # small supervised hint on strong positive reward to stabilize (hybrid, documented)
        # This keeps the demo practical while still being reward-driven.
        if reward > 0 and pred_idx == y_idx:
            target = np.zeros(k, dtype=np.float64)
            target[y_idx] = 1.0
            grad_W += 0.2 * np.outer(x, (target - baseline)) * float(reward)
            grad_b += 0.2 * (target - baseline) * float(reward)

        assert self.W is not None and self.b is not None
        self.W += self.lr * grad_W
        self.b += self.lr * grad_b
        self.updates += 1
        self._pending = False

    def fit(self, observations: List[Dict[str, Any]], labels: List[str]) -> None:
        """Convenience supervised warm-start is NOT used by default; use reward loop."""
        # No-op: reward decoder learns via predict/apply_feedback.
        self.observe_for_scaling(observations)
