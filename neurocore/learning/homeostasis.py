"""Homeostatic plasticity helpers.

These are simple computational homeostasis mechanisms used to stabilize activity.
They are optional and intentionally separate from the core LIF step.

Implemented
-----------
- rate_homeostatic_scaling: multiplicative scaling of excitatory weights toward a
  target firing rate based on observed mean rates.

Not a complete biological homeostasis model.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class HomeostasisConfig:
    enabled: bool = False
    target_rate_hz: float = 8.0
    eta: float = 0.01
    min_scale: float = 0.9
    max_scale: float = 1.1


def rate_homeostatic_scaling(weights: np.ndarray, pre_is_exc: np.ndarray, observed_rates_hz: np.ndarray,
                             cfg: HomeostasisConfig) -> np.ndarray:
    """Scale excitatory synapse weights based on post-synaptic firing-rate error.

    For each synapse with excitatory pre neuron, scale by:
        s = clip(1 + eta * (target - post_rate) / max(target, eps), min_scale, max_scale)
    Inhibitory synapses are left unchanged.

    Returns a new weight array.
    """
    w = np.asarray(weights, dtype=np.float32).copy()
    pre_is_exc = np.asarray(pre_is_exc, dtype=bool)
    rates = np.asarray(observed_rates_hz, dtype=np.float32).ravel()
    target = float(cfg.target_rate_hz)
    if target <= 0:
        return w
    # this helper expects caller to pass per-synapse post rates or handle externally;
    # keep simple: global scaling by mean exc rate.
    mean_rate = float(np.mean(rates)) if rates.size else 0.0
    err = (target - mean_rate) / max(target, 1e-9)
    scale = float(np.clip(1.0 + cfg.eta * err, cfg.min_scale, cfg.max_scale))
    w[pre_is_exc] = w[pre_is_exc] * scale
    return w
