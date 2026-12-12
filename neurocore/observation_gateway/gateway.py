from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Set
import numpy as np

from neurocore.measurement.recorder import record_measurements, get_modality_profile
from neurocore.simulator.engine import TrialResult


# Fields the decoder is allowed to receive (observation payload).
# Anything not listed here is blocked.
ALLOWED_OBSERVATION_FIELDS: Set[str] = {
    "trial_id",
    "modality",
    "dt_ms",
    "duration_ms",
    "n_neurons",
    "neuron_types",
    "time_ms",
    "spike_times_ms",
    "spike_counts",
    "mean_firing_rate_hz",
    "inter_spike_intervals_ms",
    "population_rate_hz",
    "membrane_mv",
    "lfp_proxy_mv",
    "spike_train_binary",
    "excitatory_inhibitory_rate_hz",
    "synaptic_input_nA",
    "measurement_profile",
}

# Fields that must NEVER leak to the decoder.
FORBIDDEN_FIELDS: Set[str] = {
    "stimulus",
    "stimulus_label",
    "label",
    "target",
    "ground_truth",
    "input_text",
    "word",
    "seed",
    "trial_seed",
    "config",
    "encoder",
    "syn_pre",
    "syn_post",
    "syn_w",
    "syn_delay",
    "weights",
    "connectivity",
    "rng",
    "mapping_seed",
    "encoding_mode",
}


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, list):
        return [_sanitize_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_value(v) for k, v in value.items()}
    return value


def export_observation(trial: TrialResult, modality: str = "extracellular_sim") -> Dict[str, Any]:
    """Convert internal trial result into a decoder-safe observation.

    This is the ONLY path from simulator output to decoder input.
    """
    raw = record_measurements(trial, modality=modality)
    profile = get_modality_profile(modality)
    allowed = set(ALLOWED_OBSERVATION_FIELDS)

    # Also enforce modality profile: if modality doesn't allow a measurement, drop it.
    modality_allowed = set(profile.allowed_measurements) | {
        "trial_id", "modality", "dt_ms", "duration_ms", "n_neurons", "neuron_types", "time_ms", "measurement_profile"
    }

    obs: Dict[str, Any] = {}
    for k, v in raw.items():
        if k in FORBIDDEN_FIELDS:
            continue
        if k not in allowed:
            continue
        if k not in modality_allowed:
            continue
        obs[k] = _sanitize_value(v)

    # Final safety check
    for forbidden in FORBIDDEN_FIELDS:
        if forbidden in obs:
            raise RuntimeError(f"Observation gateway leakage: forbidden field '{forbidden}' present")

    return obs


def observation_schema(modality: str = "extracellular_sim") -> Dict[str, Any]:
    profile = get_modality_profile(modality)
    return {
        "modality": profile.name,
        "allowed_fields": sorted(list((set(profile.allowed_measurements) | {
            "trial_id", "modality", "dt_ms", "duration_ms", "n_neurons", "neuron_types", "time_ms", "measurement_profile"
        }) & ALLOWED_OBSERVATION_FIELDS)),
        "forbidden_fields": sorted(list(FORBIDDEN_FIELDS)),
        "notes": profile.notes,
    }
