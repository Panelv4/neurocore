# NeuroCore Measurement Modalities

Date: 2026-12-11  
Status: prototype catalog (synthetic only)

## Principles

- Measurements are exported only through the observation gateway.
- The decoder receives observation payloads, never labels or simulator internals.
- "Sim"/"proxy" modalities are not real human recordings.
- A modality may hide measurements that exist in the simulator.

## Catalog (implemented)

| Measurement | Type | Unit | Source | Derivation | Notes |
|---|---|---:|---|---|---|
| `spike_times_ms` | event | ms | simulator spike events | per-neuron spike threshold crossings | Real simulation event times. |
| `spike_counts` | count | spikes | simulator spike events | count per neuron over trial | Derived from spike events. |
| `mean_firing_rate_hz` | rate | Hz | simulator spike events | spike_count / duration | Derived. |
| `population_rate_hz` | population_rate | Hz | simulator spike events | population spike count per time bin | Derived aggregate. |
| `lfp_proxy_mv` | lfp_like_proxy | mV (synthetic proxy) | simulator aggregate | negative mean membrane deviation from rest (smoothed) | SYNTHETIC PROXY. Not real LFP/EEG. |
| `membrane_mv` | membrane_potential | mV | simulator state | LIF/ALIF membrane variable | Internal state exposed only in `intracellular_sim` modality. |
| `synaptic_input_nA` | synaptic_current | nA | simulator state | total input current | Internal state exposed only in `intracellular_sim` modality. |

## Modality profiles (implemented)

### `intracellular_sim`
- Description: Intracellular-like synthetic access (research/debug profile).
- Allowed: spike_times_ms, spike_counts, mean_firing_rate_hz, membrane_mv, synaptic_input_nA, population_rate_hz, lfp_proxy_mv.
- Hidden: none of the listed simulator measurements except connectivity/weights/seeds which are always hidden.
- Limits: not physically attainable at whole-network scale in humans; synthetic only.

### `extracellular_sim`
- Description: Extracellular-like synthetic profile.
- Allowed: spike_times_ms, spike_counts, mean_firing_rate_hz, population_rate_hz, lfp_proxy_mv.
- Hidden: membrane_mv, synaptic_input_nA, connectivity, weights, stimulus identity.
- Limits: no electrode geometry/tissue filtering; not equivalent to real extracellular recordings.

### `lfp_like`
- Description: Aggregate-only synthetic LFP-like proxy profile.
- Allowed: population_rate_hz, lfp_proxy_mv.
- Hidden: per-neuron spikes/membrane/synaptic currents/connectivity/weights/stimulus.
- Limits: proxy only; point-neuron aggregate is not a biophysical EEG forward model (see NC-SR-009..011).

## Forbidden fields (never exported to decoder)

`stimulus`, `stimulus_label`, `label`, `trial_seed`, `seed`, `config`, `weights`, `synapses`, `connectivity`, `graph`, `encoding`, `input_vector`, `input_text`.

## Evidence / verification

- Code: `neurocore/measurement/registry.py`, `neurocore/measurement/recorder.py`, `neurocore/observation_gateway/gateway.py`.
- Tests: `tests_neurocore/test_neurocore.py`, `tests_neurocore/test_neurocore_storage_and_api.py`.
- Scientific limitation basis: NC-SR-009..011 (proxy/EEG-LFP limitations).
