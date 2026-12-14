# Phase 11 Encoder / Pipeline Audit

Date: 2026-12-11
Branch: `arena/e156fec1-neurocore`
Scope: actual source inspection before Phase 11 experiments (no assumptions from Phase 10 docs alone).

## Inspected code paths

- `neurocore/simulator/engine.py` — `StimulusConfig`, `LinguisticEncoder`, `Simulator._build_network()`, `Simulator.run_trial()`, `NetworkConfig`.
- `neurocore/measurement/recorder.py` — observation field extraction.
- `neurocore/measurement/registry.py` — modality/profile definitions.
- `neurocore/observation_gateway/gateway.py` — allowlist/blocklist and export path.
- `neurocore/experiments/controller.py` — trial generation, dataset assembly, scoring.
- `neurocore/experiments/splits.py` — split manifest, sealed labels, decoder-safe loader.
- `neurocore/decoder/base.py` / `baselines.py` / `temporal.py` / `classical.py` / `reward.py` — feature extraction and decoder inputs.
- `neurocore/evaluation/runner.py` / `evaluation/ablations.py` — evaluation flow.
- `scripts/run_phase10_validation.py` and `artifacts/large_scale_validation/*` — Phase 10 evidence.

## Stimulus -> response trace (actual code)

1. **Stimulus source**: `ExperimentController.generate_dataset()` iterates `stimuli` and calls `sim.run_trial(stimulus=stim, trial_id=..., trial_seed=...)`. Stimulus string is passed directly to simulator.
2. **Encoder mapping (Phase 10 / pre-Phase 11)**: `Simulator._build_network()` created `LinguisticEncoder(n_input_neurons=min(cfg.stimulus.input_neurons, cfg.n_excitatory), seed=cfg.seed)`. `LinguisticEncoder._build_projection()` used a global RNG seeded by `seed` to create a dense random projection matrix `(n_input_neurons, char_vocab)`. `LinguisticEncoder.encode()` converted chars to indices with `ord(ch) % char_vocab` and for each char also activated `idx2=(ord(ch)+i*7) % n_input_neurons` and `idx3=(ord(ch)*3+i*11) % n_input_neurons` (deterministic char-index formula), then multiplied by the seed-derived projection and clipped to `[0,1]`.
3. **Injection**: `run_trial()` added `encoder.encode(...)*amp_nA` to external current for the first `n_input` excitatory neurons for the first 50 ms.
4. **Dynamics**: LIF/ALIF simulation with recurrent synapses/noise; spike trains, rates, membrane, LFP proxy, population rate recorded.
5. **Measurement**: `record_measurements()` extracted allowed measurements (spike times/counts/rates, population rate, LFP proxy, membrane where profile allows, etc.).
6. **Gateway**: `export_observation()` copied only allowlisted fields and blocked forbidden fields (`stimulus`, `label`, `seed`, `trial_seed`, config/connectivity/weights, etc.). It did not export metadata.
7. **Decoder features**: `extract_observation_features()` used per-neuron `mean_firing_rate_hz` (identity-preserving vector) plus aggregate summaries. `extract_observation_sequence()` used binned population/temporal aggregates (less identity-preserving, but static summary paths still included aggregate stats derived from per-neuron rates in some modes).
8. **Evaluation**: controller held ground truth labels; runner computed metrics by comparing predictions to labels. Split manifests contained opaque IDs; blind labels were sealed.

## Label-correlated shortcut audit

### Confirmed shortcuts / risks

| ID | Location | Mechanism | Severity | Status |
|---|---|---|---|---|
| S1 | `engine.LinguisticEncoder.encode` | Deterministic char-index formula (`ord(ch)%...`, `(ord(ch)+i*7)%...`, `(ord(ch)*3+i*11)%...`) maps same stimulus to same input-neuron indices regardless of config seed. This creates a stable neuron-index signature per stimulus. | **Critical** | Confirmed by code + probe (same stimulus, different config seed => overlapping top input neurons; Phase 10 near-perfect held-out). Addressed by Phase 11 Conditions B/C (randomized mapping). |
| S2 | `engine.LinguisticEncoder._build_projection` / `Simulator._build_network` | Projection matrix is deterministic given simulator/config seed (`seed=cfg.seed`) and fixed input-neuron count. Same seed => same projection. | High | Reproducible but coupled to config seed; fixed_global baseline preserves it. B/C use separate mapping seed/mode. |
| S3 | `engine.run_trial` trial seed fallback | `trial_seed = seed*100000 + abs(hash(trial_id))%100000 + abs(hash(stimulus))%100000` includes stimulus hash when trial_seed omitted. | Medium | Can make dynamics stimulus-correlated beyond intended encoding. Phase 10/runner generally passed explicit `trial_seed`s; Phase 11 scripts must pass explicit trial seeds and record them. |
| S4 | `decoder.base.extract_observation_features` default | Preserves per-neuron rate/count ordering (`mean_firing_rate_hz` vector), enabling neuron-index identity readout. | **Critical for C** | Expected for neuron-index baseline; Phase 11 adds `population_invariant` feature_set that destroys neuron identity. |
| S5 | dataset/controller-side records | Dataset records contain stimulus/label/config/metadata including seeds. | Low (controller-side only) | Not passed to decoder; gateway blocks forbidden fields. Must remain controller-only. |
| S6 | `encoding_mode`/`mapping_seed` metadata | New Phase 11 metadata could leak if exported. | Medium | Added to gateway forbidden fields; not in allowlist; not emitted by recorder. |
| S7 | split manifests | Manifests include stimulus labels in controller-only sealed mapping; decoder-safe loader exists. | Low | Existing Phase 10 control; preserved. |
| S8 | topology identity | Topology/config differences may correlate with train/test if not controlled. | Medium | Phase 11 uses explicit topology splits and keeps network size/noise/model controlled; mapping seeds/topology seeds recorded. |

### Checks with no leak found

- Gateway allowlist does not include stimulus/label/seed/trial_seed/mapping_seed/encoding_mode/config/connectivity/weights.
- Recorder does not emit metadata or mapping fields.
- Decoder APIs consume observation dicts only; no code path passes TrialResult/config.
- No file-path/name leak used by decoders (Phase 11 scripts avoid filename-as-label).

## Phase 11 code changes made (minimal)

- `neurocore/simulator/engine.py`: added `StimulusConfig.encoding_mode` (`fixed_global` default, `run_randomized_shared`, `topology_randomized`) and `StimulusConfig.mapping_seed`; rewired `LinguisticEncoder` to use a controller-provided mapping seed for randomized modes and to randomize char-index -> input-neuron assignments per mapping seed while keeping the same projection/normalization structure. Default remains `fixed_global` for backward compatibility.
- `neurocore/observation_gateway/gateway.py`: added `mapping_seed` and `encoding_mode` to forbidden fields (defense in depth).
- `neurocore/decoder/base.py`: added `feature_set` (`neuron_index` default, `population_invariant`, `combined`) and permutation-invariant distribution summaries; default neuron-index path preserved exactly.
- Decoders (`baselines.py`, `temporal.py`, `classical.py`, `reward.py`): added optional `feature_mode`/`feature_set` plumbing with backward-compatible defaults.

## Remaining risks (must be reported)

- Condition A is confounded by S1/S4 by design (baseline only).
- Condition B removes the global fixed index signature but still uses a shared mapping within a run; a decoder can learn that run's mapping if train/test share it (expected). Generalization across runs is the real test.
- Condition C removes shared mapping across topologies; this is expected to be hard and may destroy neuron-index decodability. A negative result is scientifically acceptable.
- Population-invariant features can still carry stimulus information through aggregate dynamics; they are not guaranteed to decode well.
- The simulator is a deterministic/stochastic proxy, not biological ground truth; no mind-reading/semantic-decoding claim is justified.
