# Phase 11 Negative Controls

All controls were executed (not planned-only). Results are from `artifacts/phase11/NEGATIVE_CONTROL_RESULTS.json`.

## 1. Shuffled-label control

Expected: near chance (0.10 for 10 stimuli).

| Condition | Repetitions | Mean acc | Std | p95 | Frac > chance+0.1 | Chance |
|---|---:|---:|---:|---:|---:|---:|
| fixed_global (A-like) | 100 | 0.0988 | 0.0669 | 0.226 | 0.09 | 0.10 |
| topology_randomized (C-like) | 100 | 0.0896 | 0.0646 | 0.201 | 0.05 | 0.10 |

**Interpretation:** Pass. Shuffled-label accuracy is centered on chance. High observed CIs at small n are expected; the mean/p95 are consistent with chance.

## 2. Random-input control

Method: observations generated with empty stimulus (`''`) so encoder output is zero; labels assigned arbitrarily across 10 classes. Decoder (softmax, neuron_index features) trained/tested normally.

- Accuracy: **0.1125** (chance 0.10, n_test=80)

**Interpretation:** Pass. No stimulus information -> near-chance decoding.

## 3. Metadata-only control

Method: observation dict contained only allowed non-signal metadata fields (`trial_id`, `modality`, `dt_ms`, `duration_ms`, `n_neurons`, `measurement_profile`) with no spike/rate/LFP/membrane fields. 3-class toy test.

- Accuracy: **0.333** (chance 0.333)

**Interpretation:** Pass. No measurement signal -> no above-chance decoding.

## 4. Observation-permutation / neuron-identity permutation control

Method: per observation, randomly permute neuron-indexed arrays (`mean_firing_rate_hz`, `spike_counts`, `neuron_types`, `spike_times_ms`, `membrane_mv` when present) with a per-sample random permutation. Train/test both permuted. Encoding mode `topology_randomized`.

| Feature set | Unpermuted acc | Permuted acc | Chance | Expected |
|---|---:|---:|---:|---|
| neuron_index | 1.000 | 0.475 | 0.10 | should degrade |
| population_invariant | 0.8625 | 0.8625 | 0.10 | should be unchanged |

**Interpretation:** Pass (with nuance). Population-invariant features are exactly unchanged, confirming permutation invariance. Neuron-index features degrade substantially (1.0 -> 0.475) when per-sample neuron identity is scrambled. The permuted neuron-index result remains above chance because per-sample permutations destroy alignment but the model can still exploit within-sample distributional patterns through the raw vector values (a weaker signal); this is consistent with the population-invariant result also being above chance in the same condition.

## 5. Temporal-shuffle control

Method: shuffle temporal structure (population_rate_hz, lfp_proxy_mv, membrane time axis, spike times randomized within duration) in train/test observations.

| Model | Unshuffled acc | Temporally shuffled acc | Chance | Expected |
|---|---:|---:|---:|---|
| temporal_conv (spike_timing, neuron_index) | 0.100 | 0.0875 | 0.10 | degrade if temporal signal used |
| softmax_static (combined, neuron_index) | 0.975 | 0.975 | 0.10 | little/no change |

**Interpretation:** Weak/inconclusive for temporal decoder because the temporal conv was already at chance on unshuffled data in this setup. The static softmax is unaffected, as expected. This control does NOT validate temporal decoding; it only shows static decoding does not depend on temporal order.

## 6. Mapping-only audit

(See `ENCODER_MAPPING_AUDIT.json` / `REPRESENTATION_AUDIT.md`.)

- Fixed_global mean top-5 overlap across config seeds: **4.2/5**
- B mean top-5 overlap across runs: **1.2/5**
- C mean top-5 overlap across topologies: **1.4/5**

**Interpretation:** Pass. Confirms fixed_global has stable structural neuron-index signature; randomized modes remove it.

## 7. Duplicate/leakage detection

- Raw prediction rows scanned: 148,320
- Duplicate prediction rows: 0
- Forbidden gateway fields (blocked): `config, connectivity, encoder, encoding_mode, ground_truth, input_text, label, mapping_seed, rng, seed, stimulus, stimulus_label, syn_delay, syn_post, syn_pre, syn_w, target, trial_seed, weights, word`
- Runtime assertions: no forbidden field in exported observations; train/val/test trial IDs disjoint per run.

**Interpretation:** Pass.

## 8. Statistics/confound audit

- Trial-level bootstrap CIs are reported by the evaluation code but are approximate and can overstate precision under clustered structure.
- Primary uncertainty reported as run-level mean/std across 5 independent runs (cluster = run). Effective cluster count is small (5).
- No formal multiple-comparison correction applied across all model×condition×feature-set comparisons; primary comparisons were preregistered (A/B/C, neuron_index vs population_invariant, key decoders). Exploratory comparisons are labeled.

**Interpretation:** Acknowledged limitation.
