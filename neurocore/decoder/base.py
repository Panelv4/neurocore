from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class Prediction:
    trial_id: str
    predicted_label: str
    confidence: float
    model_name: str
    model_version: str
    probabilities: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "predicted_label": self.predicted_label,
            "confidence": self.confidence,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "probabilities": self.probabilities,
            "metadata": self.metadata,
        }


def extract_observation_features(obs: Dict[str, Any]) -> np.ndarray:
    """Extract a fixed-length numeric feature vector from an observation.

    The decoder uses ONLY this observation-derived vector. No simulator internals.
    """
    feats: List[float] = []

    # per-neuron mean firing rates (most common neural decoding feature)
    if "mean_firing_rate_hz" in obs:
        rates = np.asarray(obs["mean_firing_rate_hz"], dtype=np.float32).ravel()
        feats.extend(rates.tolist())
        feats.append(float(np.mean(rates)))
        feats.append(float(np.std(rates)))
        feats.append(float(np.max(rates)))
    else:
        # fallback: derive from spike counts
        counts = np.asarray(obs.get("spike_counts", []), dtype=np.float32).ravel()
        dur_s = max(float(obs.get("duration_ms", 1000)) / 1000.0, 1e-9)
        rates = counts / dur_s
        feats.extend(rates.tolist())
        if len(rates):
            feats.extend([float(np.mean(rates)), float(np.std(rates)), float(np.max(rates))])
        else:
            feats.extend([0.0, 0.0, 0.0])

    # exc/inh rates
    if "excitatory_inhibitory_rate_hz" in obs:
        ei = np.asarray(obs["excitatory_inhibitory_rate_hz"], dtype=np.float32).ravel()
        feats.extend(ei.tolist())
    else:
        feats.extend([0.0, 0.0])

    # population rate summary
    if "population_rate_hz" in obs:
        pr = np.asarray(obs["population_rate_hz"], dtype=np.float32).ravel()
        if len(pr):
            feats.extend([float(np.mean(pr)), float(np.std(pr)), float(np.max(pr)), float(np.min(pr))])
            # coarse temporal bins (10 bins)
            bins = np.array_split(pr, min(10, len(pr)))
            feats.extend([float(np.mean(b)) for b in bins])
        else:
            feats.extend([0.0] * 14)
    else:
        feats.extend([0.0] * 14)

    # LFP proxy summary
    if "lfp_proxy_mv" in obs:
        lfp = np.asarray(obs["lfp_proxy_mv"], dtype=np.float32).ravel()
        if len(lfp):
            feats.extend([float(np.mean(lfp)), float(np.std(lfp)), float(np.min(lfp)), float(np.max(lfp))])
            # coarse temporal bins
            bins = np.array_split(lfp, min(10, len(lfp)))
            feats.extend([float(np.mean(b)) for b in bins])
        else:
            feats.extend([0.0] * 14)
    else:
        feats.extend([0.0] * 14)

    # spike count total / sparsity
    if "spike_counts" in obs:
        counts = np.asarray(obs["spike_counts"], dtype=np.float32).ravel()
        feats.append(float(np.sum(counts)))
        feats.append(float(np.mean(counts > 0)) if len(counts) else 0.0)
    else:
        feats.extend([0.0, 0.0])

    return np.asarray(feats, dtype=np.float32)


def align_feature_vector(x: np.ndarray, dim: int) -> np.ndarray:
    """Pad/truncate a feature vector to a fixed dimension.

    This is a defensive compatibility measure for cross-config evaluations where
    observation dimensionality may differ. It does NOT leak simulator internals.
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    if x.shape[0] == dim:
        return x
    if x.shape[0] > dim:
        return x[:dim]
    out = np.zeros((dim,), dtype=np.float32)
    out[: x.shape[0]] = x
    return out
