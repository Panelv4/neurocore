from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List


@dataclass(frozen=True)
class MeasurementSpec:
    name: str
    category: str
    description: str
    dtype: str
    unit: str
    source: str  # simulator_state | derived
    availability: str  # intracellular | extracellular | lfp | eeg_like | all
    notes: str = ""


MEASUREMENTS: List[MeasurementSpec] = [
    MeasurementSpec("spike_times_ms", "event", "Per-neuron spike timestamps.", "list[float32[]]", "ms", "simulator_state", "intracellular/extracellular", "Direct spike events from threshold crossings."),
    MeasurementSpec("spike_counts", "event", "Per-neuron spike count over trial.", "int32[n_neurons]", "count", "derived", "all", "Derived from spike events."),
    MeasurementSpec("mean_firing_rate_hz", "event", "Per-neuron mean firing rate over trial.", "float32[n_neurons]", "Hz", "derived", "all", "spike_count / duration."),
    MeasurementSpec("inter_spike_intervals_ms", "event", "Per-neuron inter-spike intervals.", "list[float32[]]", "ms", "derived", "intracellular/extracellular", "Derived from spike times."),
    MeasurementSpec("population_rate_hz", "population", "Network population firing rate over time.", "float32[n_steps]", "Hz", "derived", "all", "Spikes per step normalized by N and dt."),
    MeasurementSpec("membrane_mv", "electrical", "Membrane potential over time.", "float32[n_neurons,n_steps]", "mV", "simulator_state", "intracellular", "Internal simulator state; not available in scalp EEG."),
    MeasurementSpec("lfp_proxy_mv", "electrical", "Mean membrane potential proxy (LFP-like aggregate).", "float32[n_steps]", "mV", "derived", "lfp/eeg_like", "Simplified proxy; not a validated biophysical LFP/ECoG model."),
    MeasurementSpec("spike_train_binary", "event", "Binned spike train matrix.", "uint8[n_neurons,n_steps]", "boolean", "derived", "intracellular/extracellular", "Binned from spike times at simulation dt."),
    MeasurementSpec("excitatory_inhibitory_rate_hz", "population", "Mean firing rates for excitatory/inhibitory populations.", "float32[2]", "Hz", "derived", "all", "Derived from spike counts and neuron types."),
    MeasurementSpec("synaptic_input_nA", "synaptic", "Total synaptic+external input current over time.", "float32[n_neurons,n_steps]", "nA", "simulator_state", "intracellular", "Internal simulator variable."),
]


def measurement_catalog() -> List[Dict[str, Any]]:
    return [asdict(m) for m in MEASUREMENTS]
