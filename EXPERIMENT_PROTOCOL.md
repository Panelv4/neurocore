# Neurocore Hackathon — Controlled Experiment Protocol (Phase 2)

**Date:** 2026-12-24 (preregistered BEFORE execution)
**Status:** frozen protocol — any deviation during execution must be logged in `EXPERIMENT_RESULTS.md` §"Deviations"
**Depends on:** `HACKATHON_AUDIT.md` (Phase 1, baseline documented at commit `44c4687`)
**Execution entry point:** `scripts/run_hackathon_comparison.py`

---

## 1. Research question

Under identical datasets, splits, features, and evaluation conditions, how do the three model families compare:

1. **Random baseline** (`RandomDecoder`, plus majority/rate-centroid context baselines),
2. **Supervised baseline** (`SoftmaxDecoder` primary; `MLPDecoder` secondary),
3. **Neurocore reward-modulated learning** (`RewardModulatedDecoder`, as currently implemented),

— and does the reward mechanism demonstrate an advantage?

**Primary comparison (preregistered):** `random` vs `softmax` vs `reward_full` on **balanced accuracy** in four primary cells = {encoding A, encoding B} × {within-config, held-out-config}.

**Advantage criterion (preregistered, strict):** "reward demonstrates an advantage" is claimed only if `reward_full − softmax` paired mean difference is **> 0 with a 95% seed-bootstrap CI excluding 0** in ≥ 2 of 4 primary cells, **and** `reward_full` is not below `softmax` (CI excluding 0 downward) in any remaining primary cell, **and** `reward_full` clearly exceeds `random` everywhere. Otherwise the verdict is **"no advantage demonstrated"** (which is itself a reportable result).

---

## 2. What is held constant (controlled variables)

| Factor | Value |
|---|---|
| Stimulus set | **S1 length-matched**: `bark, clam, dune, frog, hawk, limp, nest, pond, reef, swim` (10 classes; chance = 0.10; controls the Phase-12 length confound) |
| Simulator | LIF, `n_exc=80`, `n_inh=20`, `dt=1 ms`, `duration=300 ms`, `noise_std=0.8 mV`, plasticity **disabled**, `reset_state_each_trial=True` |
| Modality | `extracellular_sim` (spikes/population/LFP-proxy; no membrane, no synaptic current) |
| Features | `feature_mode="combined"`, `feature_set="neuron_index"` for **all** static decoders (existing defaults; identical vector for every method) |
| Splits | Generated **once** per (seed, encoding) and shared byte-identically by all methods (asserted by trial-ID hash in the script) |
| Train/val/test sizes | train 30/class (300), validation 10/class (100, **report-only, no tuning**), test 20/class (200) per test condition |
| Hyperparameters | Fixed a priori, **no tuning on any split**: softmax `lr=0.05, epochs=500, l2=0.01`; MLP `hidden=32, lr=0.01, epochs=400, l2=0.001`; reward `lr=0.01, ε=0.05, hint=0.2` (as implemented) |
| Evaluation | Every method predicts the **same test observations in the same order**; no method receives test-time feedback |
| Metrics | accuracy, **balanced accuracy**, **macro-F1** (+ per-class F1, confusion matrix) |
| Seeds | **5 independent seeds:** `11, 22, 33, 44, 55` (each controls topology realization, data shuffle, decoder init) |

## 3. Manipulated factors

### 3.1 Encoding condition (shortcut factor)

- **A `fixed_global`** — legacy deterministic char→neuron mapping (current default; shortcut present). Documents the *current baseline*.
- **B `topology_randomized`** — per-run random mapping (`mapping_seed = seed + 1000`, controller-side, hidden from decoder; added to `FORBIDDEN_FIELDS`). Shortcut-controlled condition.

### 3.2 Evaluation condition (generalization factor)

Per (seed, encoding):

1. **within** — same config, unseen trial seeds.
2. **heldout** — held-out config: different `seed`, perturbed noise (±~0.35 mV), perturbed synapse weights/probabilities and stimulus gain (deterministic perturbation derived from seed; modeled on `runner._make_held_out_config` but **preserving encoding fields** — a defect found in audit: the existing helper silently resets `encoding_mode/mapping_seed` to defaults). For encoding B the held-out config uses a **different `mapping_seed`** → unseen encoder mapping (the strongest available generalization test).
3. **heldout_noise{1.5,2.0,3.0}** — held-out config with `noise_std ∈ {1.2, 1.6, 2.4} mV`, using the **same trial seeds as (2)** so noise level is the only difference (paired noise robustness).

### 3.3 Methods (12)

| ID | Family | Notes |
|---|---|---|
| `random` | baseline | chance |
| `majority` | baseline | context |
| `rate_centroid` | simple supervised | context |
| `softmax` | **supervised (primary)** | existing implementation |
| `mlp` | supervised (secondary) | existing implementation |
| `softmax_labelshuffle` | **negative control** | identical to softmax but train labels permuted (seeded); must sit at chance |
| `reward_full` | **reward (primary, as-implemented baseline)** | existing `RewardModulatedDecoder`, single online pass over train, reward ±1, hybrid hint 0.2, ε=0.05 at train **and** eval |
| `reward_pure` | reward ablation | experiment-script subclass: **hint disabled** (pure three-factor-style rule) |
| `reward_shuffled` | reward ablation (contingency control) | pure rule + **yoked-permuted reward sequence** (rewards recorded from the `reward_full` pass, then permuted with a seeded permutation; reward distribution preserved, contingency broken) |
| `reward_zero` | reward ablation (no-signal control) | reward always 0 → weights frozen at init |
| `reward_full_x5` | reward budget probe | `reward_full` protocol repeated for **5 passes** over train (partial budget matching vs 500 supervised epochs) |
| `reward_greedy_eval` | reward eval artifact control | trained identically to `reward_full`, evaluated **greedily** (no ε at test) → isolates test-time exploration cost |

Ablation subclasses live in the experiment script only; **no existing model file is modified.**

### 3.4 Training protocol per method

- Supervised: `fit(train_obs, train_y)` once per (seed, encoding); scaler fit on train only.
- Reward: `observe_for_scaling(train_obs)` (unlabeled, train only), then **one** predict→feedback pass over train in shuffled order (seeded); `reward_full_x5` = 5 passes. Evaluation calls `predict` only — **no feedback on any test condition**.
- Random/majority: fit on train labels only (majority) / nothing (random).

---

## 4. Metrics, uncertainty, statistics

- **Per cell** (seed × encoding × condition × method): accuracy, balanced accuracy, macro-F1; **trial-level bootstrap 95% CI** (percentile, `n_boot=1000`, seeded) — explicitly labeled *approximate; trials share topology realization* (audit R5).
- **Across seeds** (n=5): mean, SD, min, max, all raw per-seed values published; **seed-level bootstrap CI of the paired mean difference** (`n_boot=10000`, seeded) for preregistered contrasts; sign consistency (# seeds where difference > 0). n=5 limits inference — no NHST p-values will be presented as decisive.
- **Preregistered contrasts:** `reward_full − softmax`, `reward_full − random`, `reward_pure − reward_full`, `reward_full_x5 − reward_full`, `reward_greedy_eval − reward_full`, `reward_shuffled − reward_zero`, `softmax − softmax_labelshuffle`.
- **Noise robustness:** per method, balanced accuracy vs noise multiplier; degradation slope (least-squares over {1.0,1.5,2.0,3.0}) reported per seed.
- **Shortcut sensitivity:** encoding A vs B gap per method per condition (reported as task property, not method property).
- **Learning curves:** online training accuracy every 25 feedback events for all reward variants (mean ± SD across seeds).
- **Multiplicity:** one preregistered family (the 4 primary cells × 3 contrasts); everything else labeled *secondary/exploratory*. No post-hoc endpoint switching.

## 5. Controls & validity checks (must pass or be flagged)

| Check | Expectation | If violated |
|---|---|---|
| `random` ≈ 0.10 ± CI contains 0.10 | sanity | investigate evaluation bug |
| `softmax_labelshuffle` ≈ chance | no leakage/overfit-to-trivialities | **flag leakage suspicion, halt strong claims** |
| `reward_zero` ≈ constant predictor (balanced acc ≈ 0.10) | no-update control | investigate feedback path |
| Split integrity: identical trial-ID lists fed to all methods | asserted in script | crash run |
| Gateway: no forbidden fields in any observation | asserted at generation time (existing gateway check) | crash run |
| All results labeled **synthetic** | mandatory in every output | — |

## 6. Scale & compute budget

- Simulation trials: 5 seeds × 2 encodings × (300 train + 100 val + 200 within + 200 heldout + 600 noise) = **14,000 trials** (~8–15 ms/trial → ~3–5 min CPU).
- Training/evaluation: 12 methods × 10 cells × 200 test trials + bootstraps; feature extraction cached where the existing API allows, otherwise per-predict (budgeted ≤ 15 min total).
- `--quick` smoke mode: 2 seeds × reduced counts for pre-flight validation only (never reported as results).

## 7. Deliverables mapping

| Deliverable | Source |
|---|---|
| `HACKATHON_AUDIT.md` | Phase 1 |
| `EXPERIMENT_PROTOCOL.md` | this file (frozen before run) |
| `EXPERIMENT_RESULTS.md` | Phase 3/4 write-up incl. deviations, failures, limitations |
| `scripts/run_hackathon_comparison.py` | reproducible runner (single command, seeded, writes all outputs) |
| `artifacts/hackathon/*.csv` | long results, summaries, paired contrasts, learning curves |
| `artifacts/hackathon/plots/*.png (+.pdf)` | publication-quality figures |
| Prioritized improvements | `HACKATHON_AUDIT.md` §6 (P0–P3), re-prioritized post-results in `EXPERIMENT_RESULTS.md` |

## 8. Honesty constraints (carry-over from Phase 1)

1. No real EEG claims — all data synthetic, stated in every artifact.
2. No fabricated numbers; failures and deviations recorded, not hidden.
3. Reward-vs-supervised numbers always printed next to the hybrid-hint / ε-greedy / budget disclosures.
4. `fixed_global` (encoding A) results are labeled *shortcut-present ceiling* wherever they appear.
5. Near-chance results are reported as-is; no endpoint switching after seeing results.
