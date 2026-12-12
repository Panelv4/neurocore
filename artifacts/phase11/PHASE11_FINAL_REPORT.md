# Phase 11 Final Report — Encoder Independence, Representation Generalization & Neural Information Validation

**Date:** 2026-12-11  
**Branch:** `arena/e156fec1-neurocore` (commit recorded in git log / push output)  
**Status:** Completed (real run executed; see limits below)

## 1. Objective

Phase 10 showed near-perfect stimulus decoding on held-out topologies, but the audit identified a major confound: the `LinguisticEncoder` used a deterministic global char-index mapping (`ord(ch)%n` plus fixed offsets) that creates a stable neuron-index signature per stimulus. Phase 11 tests whether decoding survives when that shortcut is removed.

## 2. What was inspected

Actual code inspected before changes: `neurocore/simulator/engine.py`, `neurocore/measurement/recorder.py`, `neurocore/observation_gateway/gateway.py`, `neurocore/experiments/controller.py`, `neurocore/experiments/splits.py`, `neurocore/decoder/{base,baselines,temporal,classical,reward}.py`, `neurocore/evaluation/{runner,metrics,ablations}.py`, `scripts/run_phase10_validation.py`, `artifacts/large_scale_validation/*`. Findings are in `ENCODER_AUDIT.md`.

## 3. Code changes (minimal, backward-compatible)

- `neurocore/simulator/engine.py`: added `StimulusConfig.encoding_mode` (`fixed_global` default / `run_randomized_shared` / `topology_randomized`) and `StimulusConfig.mapping_seed`. `LinguisticEncoder` now supports randomized char-index→neuron assignment per mapping seed while preserving projection/normalization structure. Default behavior remains `fixed_global`.
- `neurocore/observation_gateway/gateway.py`: added `mapping_seed` and `encoding_mode` to FORBIDDEN_FIELDS (defense in depth).
- `neurocore/decoder/base.py`: added `feature_set` (`neuron_index` default, `population_invariant`, `combined`) and permutation-invariant distributional summaries. Default neuron-index path preserved exactly (verified by shape/value check).
- `neurocore/decoder/{baselines,temporal,classical,reward}.py`: optional `feature_mode`/`feature_set` plumbing with backward-compatible defaults.
- `scripts/run_phase11_validation.py`: Phase 11 staged runner.

All existing tests pass after changes: `pytest tests tests_neurocore -q` → **47 passed**.

## 4. Conditions (executed)

- **A: fixed_global** — baseline, deterministic char-index mapping (Phase 10-like shortcut present).
- **B: run_randomized_shared** — fresh random mapping seed per independent run; shared across topologies within the run; hidden from decoder.
- **C: topology_randomized** — fresh random mapping seed per topology; hidden from decoder; train on some topologies, test on held-out topology with unseen mapping.

Controlled across conditions: stimuli, labels, network size (80e/20i), duration (300 ms), dt (1 ms), LIF model, noise std (0.8), measurement modality (`extracellular_sim`), decoder hyperparameters, sample counts, split policy. Mapping seeds/modes recorded in controller-side manifests/results.

## 5. Scale (actual)

- 10 stimuli, chance = 0.10
- 6 topologies/run (4 train / 1 val / 1 test)
- 20 trials per stimulus per topology = 200 trials/topology = 1,200 trials/run
- 5 independent runs per condition
- 3 conditions
- **Total unique simulation trials: 18,000** (plus control trials)
- Held-out test set per run: 200 trials
- Raw prediction rows saved: 148,320
- Runtime: ~1,054 seconds (~17.6 minutes) for the full run on the sandbox (CPU).

This is a real but limited-scale run. It is not millions of trials. The limitation is documented.

## 6. Main results (held-out topology, mean ± std across 5 runs)

### Neuron-index features (identity-preserving)

| Condition | Softmax | MLP | Rate-centroid | Reward-modulated | Temporal conv | Reservoir |
|---|---:|---:|---:|---:|---:|---:|
| A fixed_global | 0.978 ± 0.020 | 0.899 ± 0.063 | 0.948 ± 0.028 | 0.839 ± 0.053 | 0.097 ± 0.007 | 0.106 ± 0.007 |
| B run_randomized_shared | 0.998 ± 0.002 | 0.989 ± 0.006 | 0.987 ± 0.010 | 0.948 ± 0.006 | 0.093 ± 0.016 | 0.100 ± 0.002 |
| C topology_randomized | 0.257 ± 0.040 | 0.184 ± 0.057 | 0.160 ± 0.071 | 0.147 ± 0.035 | 0.076 ± 0.025 | 0.099 ± 0.019 |

### Population-invariant features (no neuron identity)

| Condition | Softmax | MLP | Rate-centroid | Reward-modulated | Temporal conv | Reservoir |
|---|---:|---:|---:|---:|---:|---:|
| A fixed_global | 0.693 ± 0.042 | 0.510 ± 0.062 | 0.284 ± 0.037 | 0.424 ± 0.034 | 0.097 ± 0.007 | 0.106 ± 0.007 |
| B run_randomized_shared | 0.940 ± 0.031 | 0.772 ± 0.054 | 0.388 ± 0.031 | 0.590 ± 0.056 | 0.093 ± 0.016 | 0.100 ± 0.002 |
| C topology_randomized | 0.506 ± 0.079 | 0.328 ± 0.054 | 0.181 ± 0.022 | 0.248 ± 0.072 | 0.076 ± 0.025 | 0.099 ± 0.019 |

### Within-topology reference (Condition C, same mapping)

| Feature set | Softmax | MLP | Rate-centroid |
|---|---:|---:|---:|
| neuron_index | 0.998 ± 0.002 | 0.994 ± 0.003 | 0.988 ± 0.008 |
| population_invariant | 0.922 ± 0.024 | 0.773 ± 0.030 | 0.385 ± 0.026 |

## 7. Negative / validation controls

| Control | Result | Expected | Verdict |
|---|---:|---:|---|
| Shuffled labels (A-like) | mean 0.099, std 0.067, p95 0.226 (chance 0.10, 100 reps) | ~chance | Pass |
| Shuffled labels (C-like) | mean 0.090, std 0.065, p95 0.201 (chance 0.10, 100 reps) | ~chance | Pass |
| Random input (empty stimulus) | 0.113 (chance 0.10) | ~chance | Pass |
| Metadata-only observation | 0.333 (chance 0.333) | ~chance | Pass |
| Neuron-identity permutation (neuron_index) | 1.000 -> 0.475 | degrade | Pass (degraded) |
| Neuron-identity permutation (population_invariant) | 0.8625 -> 0.8625 | unchanged | Pass |
| Temporal shuffle (temporal_conv) | 0.100 -> 0.088 | degrade if temporal signal used | Weak/inconclusive (already at chance) |
| Temporal shuffle (static softmax) | 0.975 -> 0.975 | unchanged | Pass |
| Mapping audit overlap (fixed/B/C) | 4.2/5, 1.2/5, 1.4/5 | fixed high, randomized low | Pass |
| Duplicate/leakage audit | 0 duplicates in 148,320 rows; no forbidden obs fields | no leakage | Pass |

## 8. Paired comparisons (softmax, held-out, run-level bootstrap 95% CI)

| Feature set | A - C delta | 95% CI | B - C delta | 95% CI |
|---|---:|---:|---:|---:|
| neuron_index | +0.721 | [+0.685, +0.753] | +0.742 | [+0.695, +0.778] |
| population_invariant | +0.187 | [+0.092, +0.283] | +0.435 | [+0.318, +0.533] |

## 9. Interpretation

**Main finding (honest):** The Phase 10 near-perfect held-out-topology decoding is **not robust** to removal of mapping consistency.

- Condition A reproduces the Phase 10 pattern (high neuron-index held-out decoding).
- Condition B shows the shortcut is not the specific `ord(ch)` formula: any consistent random mapping shared across train/test topologies is enough for near-perfect neuron-index decoding.
- Condition C is the decisive test. When mapping is randomized per topology, neuron-index decoding collapses on held-out topologies (softmax 0.257, chance 0.10) while remaining near-perfect within-topology (0.998). This is direct evidence of shortcut dependence.
- Population-invariant features retain **partial above-chance** signal in C (softmax mean 0.506, range 0.368–0.585 across 5 runs), but this is far below A/B and highly variable. It suggests some aggregate stimulus information exists in the simulated dynamics, but **does not** support the original strong claim of stable, topology-invariant representation learning.

**What this means:** the project has a useful simulation/benchmark pipeline and a real shortcut finding. It does **not** yet demonstrate robust, mapping-independent neural representation decoding.

## 10. What this does NOT show

- No real brain data.
- No human thought/inner speech/emotion/mind reading.
- No semantic understanding.
- No clinical or safety claim.
- No claim that 0.506 population-invariant accuracy under one synthetic setup constitutes robust representation learning.
- No claim that temporal dynamics are informative here (temporal models were at chance).
- No guarantee that larger models would not improve C; they were not tested in this run.

## 11. Limitations

- Small effective cluster count (5 runs, 1 held-out topology per run). Run-level CIs are approximate.
- 10 stimuli, 20 trials/stimulus/topology, 6 topologies/run; limited scale.
- Temporal RNN was not included in the main matrix (temporal_conv and reservoir were; both at chance).
- No full Phase 10 modality ablation rerun in this phase (Phase 10 ablation artifact retained separately).
- No GPU/torch/sklearn; models are small NumPy implementations.
- Population-invariant feature family is simple (distributional summaries); not exhaustive.
- Mapping randomization changes encoder input structure but not network dynamics equations; this isolates the shortcut but is only one perturbation family.
- Condition C "above chance" for softmax (0.257 neuron-index, 0.506 population-invariant) warrants replication with more runs/topologies before strong interpretation.

## 12. Artifacts

All outputs are under `artifacts/phase11/`:
- `PREREGISTRATION.md`
- `ENCODER_AUDIT.md`
- `REPRESENTATION_AUDIT.md`
- `LEAKAGE_AUDIT.md`
- `POWER_ANALYSIS.md`
- `STATS_REPORT.md`
- `TOPOLOGY_GENERALIZATION.md`
- `POPULATION_FEATURE_ANALYSIS.md`
- `TEMPORAL_RESULTS.md`
- `ABLATION_RESULTS.md`
- `NEGATIVE_CONTROLS.md`
- `EXPERIMENT_MANIFEST.json`
- `CONFIG_SNAPSHOT.json`
- `REPRODUCIBLE_RUN_CONFIG.json`
- `RESULTS_SUMMARY.json`
- `RAW_PREDICTIONS.json` (148,320 rows)
- `CONDITION_A_RESULTS.json`, `CONDITION_B_RESULTS.json`, `CONDITION_C_RESULTS.json`
- `ENCODER_MAPPING_AUDIT.json`
- `FEATURE_ABLATION.json`, `PAIRED_COMPARISONS.json`, `NEGATIVE_CONTROL_RESULTS.json`
- `plots/heldout_accuracy_neuron_index.svg`
- `plots/heldout_accuracy_population_invariant.svg`
- `plots/condition_c_generalization_gap.svg`
- `plots/negative_controls.svg`

## 13. Reproducibility

- Preregistration: `artifacts/phase11/PREREGISTRATION.md` (written before full B/C evaluation).
- Config/seed manifest: `artifacts/phase11/EXPERIMENT_MANIFEST.json`, `CONFIG_SNAPSHOT.json`.
- Command: `PYTHONPATH=. .venv/bin/python scripts/run_phase11_validation.py`
- Script hashes recorded in `CONFIG_SNAPSHOT.json`.
- Deterministic seeds for runs/conditions/controls are recorded in code and manifest.

## 14. Recommendation

Do not claim robust decoding/generalization. Next steps should be: (1) replicate Condition C with more independent runs/topologies, (2) test stronger invariant feature families, (3) test whether any temporal/population code survives mapping randomization at larger scale, (4) only after synthetic robustness is established consider separate real-data validation with appropriate ethics/limitations.
