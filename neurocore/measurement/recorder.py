from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from neurocore.simulator.engine import TrialResult


@dataclass
class ModalityProfile:
    name: str
    description: str
    allowed_measurements: List[str]
    notes: str


MODALITY_PROFILES: Dict[str, ModalityProfile] = {
    "intracellular_sim": ModalityProfile(
        name="intracellular_sim",
        description="Synthetic intracellular-like access (simulation state).",
        allowed_measurements=[
            "spike_times_ms", "spike_counts", "mean_firing_rate_hz", "inter_spike_intervals_ms",
            "population_rate_hz", "membrane_mv", "lfp_proxy_mv", "spike_train_binary",
            "excitatory_inhibitory_rate_hz", "synaptic_input_nA",
        ],
        notes="Exposes simulator internal states for research/debug. Not a real electrode modality.",
    ),
    "extracellular_sim": ModalityProfile(
        name="extracellular_sim",
        description="Synthetic extracellular-like observation (spikes/population signals; no membrane potentials).",
        allowed_measurements=[
            "spike_times_ms", "spike_counts", "mean_firing_rate_hz", "inter_spike_intervals_ms",
            "population_rate_hz", "lfp_proxy_mv", "spike_train_binary", "excitatory_inhibitory_rate_hz",
        ],
        notes="No direct membrane potential or synaptic current access.",
    ),
    "lfp_like": ModalityProfile(
        name="lfp_like",
        description="Synthetic LFP-like aggregate signal (population-level proxy only).",
        allowed_measurements=[
            "population_rate_hz", "lfp_proxy_mv", "excitatory_inhibitory_rate_hz", "mean_firing_rate_hz", "spike_counts",
        ],
        notes="Aggregate proxy only. No single-neuron membrane potentials. Not a biophysical LFP model.",
    ),
}


def get_modality_profile(name: str) -> ModalityProfile:
    if name not in MODALITY_PROFILES:
        raise ValueError(f"Unknown modality profile: {name}")
    return MODALITY_PROFILES[name]


def record_measurements(trial: TrialResult, modality: str = "extracellular_sim") -> Dict[str, Any]:
    """Build an observation dict from a trial result. INTERNAL USE by observation gateway."""
    profile = get_modality_profile(modality)
    allowed = set(profile.allowed_measurements)
    obs: Dict[str, Any] = {
        "trial_id": trial.trial_id,
        "modality": modality,
        "dt_ms": trial.dt_ms,
        "duration_ms": trial.duration_ms,
        "n_neurons": trial.n_neurons,
        "neuron_types": trial.neuron_types.astype(np.int8),
        "time_ms": trial.time_ms.astype(np.float32),
    }

    if "spike_times_ms" in allowed:
        obs["spike_times_ms"] = [np.asarray(s, dtype=np.float32) for s in trial.spike_times_ms]
    if "spike_counts" in allowed:
        obs["spike_counts"] = trial.spike_counts.astype(np.int32)
    if "mean_firing_rate_hz" in allowed:
        duration_s = max(trial.duration_ms / 1000.0, 1e-9)
        obs["mean_firing_rate_hz"] = (trial.spike_counts / duration_s).astype(np.float32)
    if "inter_spike_intervals_ms" in allowed:
        obs["inter_spike_intervals_ms"] = [np.diff(s).astype(np.float32) if len(s) > 1 else np.array([], dtype=np.float32) for s in trial.spike_times_ms]
    if "population_rate_hz" in allowed:
        obs["population_rate_hz"] = trial.population_rate_hz.astype(np.float32)
    if "membrane_mv" in allowed:
        obs["membrane_mv"] = trial.membrane_mv.astype(np.float32)
    if "lfp_proxy_mv" in allowed:
        obs["lfp_proxy_mv"] = trial.lfp_proxy_mv.astype(np.float32)
    if "spike_train_binary" in allowed:
        n_steps = len(trial.time_ms)
        mat = np.zeros((trial.n_neurons, n_steps), dtype=np.uint8)
        for i, times in enumerate(trial.spike_times_ms):
            idx = np.clip((times / trial.dt_ms).astype(int), 0, n_steps - 1)
            mat[i, idx] = 1
        obs["spike_train_binary"] = mat
    if "excitatory_inhibitory_rate_hz" in allowed:
        duration_s = max(trial.duration_ms / 1000.0, 1e-9)
        exc = trial.neuron_types == 0
        inh = trial.neuron_types == 1
        exc_rate = float(trial.spike_counts[exc].mean() / duration_s) if np.any(exc) else 0.0
        inh_rate = float(trial.spike_counts[inh].mean() / duration_s) if np.any(inh) else 0.0
        obs["excitatory_inhibitory_rate_hz"] = np.array([exc_rate, inh_rate], dtype=np.float32)
    if "synaptic_input_nA" in allowed:
        obs["synaptic_input_nA"] = trial.input_current_nA.astype(np.float32)

    obs["measurement_profile"] = {
        "name": profile.name,
        "description": profile.description,
        "allowed_measurements": profile.allowed_measurements,
        "notes": profile.notes,
    }
    return obs
