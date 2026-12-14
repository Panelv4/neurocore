"""Spike-Timing-Dependent Plasticity (STDP) configuration and helpers.

The actual online application is implemented in ``neurocore.simulator.engine.Simulator``
for performance (it runs inside the simulation loop). This module provides:
- a reusable config dataclass (also re-exported by the engine)
- a small pure helper for the pair-based weight update rule
- documentation of the equations

Equations (trace-based online STDP)
-----------------------------------
Pre-synaptic trace:
    dx_pre/dt = -x_pre / tau_plus
    on pre spike: x_pre <- x_pre + 1

Post-synaptic trace:
    dx_post/dt = -x_post / tau_minus
    on post spike: x_post <- x_post + 1

Weight update (synapse pre -> post):
    on pre spike:  dw = +A_plus  * x_post
    on post spike: dw = -A_minus * x_pre
    w <- clip(w + dw, w_min, w_max)

This is a standard computational STDP rule (Bi & Poo style pair rule, trace form).
It is a model for synaptic change, not a complete biological description.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class STDPConfig:
    enabled: bool = True
    a_plus: float = 0.02
    a_minus: float = 0.024
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    w_min_exc: float = 0.05
    w_max_exc: float = 6.0
    w_min_inh: float = -6.0
    w_max_inh: float = -0.05


def stdp_pair_delta(dt_pre_minus_post_ms: float, cfg: STDPConfig) -> float:
    """Classic pair-based STDP delta for a single pre/post spike pair.

    dt = t_pre - t_post
    dt < 0 (pre before post): potentiation  +A_plus  * exp(dt/tau_plus)
    dt > 0 (post before pre): depression    -A_minus * exp(-dt/tau_minus)
    """
    dt = float(dt_pre_minus_post_ms)
    if dt < 0:
        return float(cfg.a_plus * np.exp(dt / max(cfg.tau_plus_ms, 1e-9)))
    if dt > 0:
        return float(-cfg.a_minus * np.exp(-dt / max(cfg.tau_minus_ms, 1e-9)))
    return 0.0
