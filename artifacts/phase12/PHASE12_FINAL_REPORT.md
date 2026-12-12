# Phase 12 Final Report — Population Signal Integrity & Independent Replication

**Date:** 2026-12-11  
**Branch:** `arena/e156fec1-neurocore`  
**Baseline commit:** `53e24c0` (Phase 11)  
**Phase 12 code/artifact commit:** see git log/push output for this commit (reported in final response)

## 1. Initial audit (what was found)

Inspected Phase 10/11 artifacts and actual code (`neurocore/simulator/engine.py`, encoder, measurement/gateway/decoder/splits/runner). Full audit: `artifacts/phase12/INITIAL_AUDIT.md`.

Main findings:
- **Length confound (critical):** Phase 11 stimuli were mixed length 3/4 (`cat,dog,sun,car` vs `tree,book,fish,bird,hand,rain`). Encoder emits one pulse per character (`LinguisticEncoder.encode()`), so total injected current scales with length. Population-invariant features include total spike count / mean rate / distribution stats sensitive to total drive.
- **Cross-length confusion near-zero:** Phase 11 Condition C pop-inv softmax confusion matrices showed cross-length-group errors of only 0.5–3.0% per run (2–12/400). Most accuracy came from length separation + weak within-group discrimination.
- **Char-gain confound:** `char_gain = 0.6 + 0.4*((ord(ch)%10)/10.0)` is deterministic by character (not randomized). sum_gain differs across stimuli.
- **Stimulus stats are trivially identifying:** a simple input-statistics vector (length, sum_gain, mean_gain, std_gain, unique_chars, mean_ord, char freq) uniquely identifies every Phase 11 stimulus.
- **Phase 11 control provenance discrepancies reconciled:** (a) metadata-only control reported 0.333 with chance 0.333 because it used a 3-class toy set (not 10-class) — `run_phase11_validation.py:run_metadata_only_control()`; provenance now explicit. (b) permutation-control unpermuted pop-inv 0.8625 was a within-topology/same-mapping evaluation (comparable to within-topology ~0.92), not held-out-topology C (0.506); Phase 11 report did not label this scope clearly enough.
- **No observation-path leak found:** gateway forbids stimulus/label/seed/mapping/config/connectivity; runtime assertions pass.

## 2. Stimulus shortcuts identified

1. Length -> pulse count -> total activity (dominant for S0).
2. Char-gain sum/mean -> input amplitude.
3. Char identity/frequency -> unique stimulus signature.
4. Position/order -> encoder position-sensitive mapping (real input difference, not a leak).
5. Unequal length-group class counts in S0 (4 vs 6).

## 3. Controlled stimulus datasets

Defined in `artifacts/phase12/STIMULUS_DESIGN.md` / `STIMULUS_MATCHING_RESULTS.json`.

- **S0_original:** `cat,dog,sun,car,tree,book,fish,bird,hand,rain` (mixed 3/4 chars). Input-stats baselines: coarse 1.0, charfreq 1.0, full_order 1.0.
- **S1_length_matched:** `bark,clam,dune,frog,hawk,limp,nest,pond,reef,swim` (all 4 chars; sum_gain 2.52–3.72 varies). Input-stats: coarse 0.90, charfreq 1.0, full_order 1.0.
- **S2_anagram_order:** `tops,stop,pots,opts,post,spot,ptos,tpos,opst,sotp` (same length 4, same char multiset {o,p,s,t}, same sum_gain 2.96, same freq; order differs only). Input-stats: coarse 0.10 (chance), charfreq 0.10 (chance), full_order 1.0.

Input-statistics baselines are diagnostic (stimulus-string stats only, no neural simulation). They show what is identifiable from simple statistics.

## 4. Results (Conditions A/B/C)

Executed: 5 runs × 6 topologies/run (4 train/1 val/1 held-out test) × 10 stimuli × 20 trials/stim = 6,000 trials per condition-set. 7 combos (S0 C; S1 A/B/C; S2 A/B/C) = 42,000 simulation trials. Runtime ~1804s. (S0 A/B reference exists in Phase 11.)

### Held-out topology (mean ± std across 5 runs, chance 0.10)

| Set | Cond | Pop-inv softmax | Neuron-index softmax | Input-stats coarse | Input-stats charfreq |
|---|---|---:|---:|---:|---:|
| S0 original | C | 0.520 ± 0.094 | 0.267 ± 0.051 | 1.000 | 1.000 |
| S1 length-matched | A | 0.696 ± 0.016 | 0.964 ± 0.015 | 0.900 | 1.000 |
| S1 length-matched | B | 0.941 ± 0.027 | 1.000 ± 0.000 | 0.900 | 1.000 |
| S1 length-matched | C | 0.391 ± 0.080 | 0.162 ± 0.051 | 0.900 | 1.000 |
| S2 anagram-order | A | 0.483 ± 0.031 | 0.968 ± 0.015 | 0.100 | 0.100 |
| S2 anagram-order | B | 0.894 ± 0.065 | 1.000 ± 0.001 | 0.100 | 0.100 |
| S2 anagram-order | C | 0.381 ± 0.127 | 0.110 ± 0.069 | 0.100 | 0.100 |

S2 Condition C pop-inv softmax per-run: [0.455, 0.513, 0.185, 0.278, 0.473] (unstable; 1/5 runs near chance).

### Within-topology vs held-out (Condition C)

| Set | Feature | Within-topology | Held-out | Gap |
|---|---|---:|---:|---:|
| S1 | pop-inv softmax | 0.885 ± 0.016 | 0.391 ± 0.080 | 0.494 |
| S1 | neuron-index softmax | 0.995 ± 0.003 | 0.162 ± 0.051 | 0.833 |
| S2 | pop-inv softmax | 0.826 ± 0.022 | 0.381 ± 0.127 | 0.445 |
| S2 | neuron-index softmax | 0.986 ± 0.013 | 0.110 ± 0.069 | 0.876 |

## 5. Did population-level information survive stimulus-statistics controls?

**Partially, weakly, and unstably.**
- Removing length confound (S0->S1, Condition C pop-inv): 0.520 -> 0.391 (drop of 0.129). Length was a real confound.
- S1 still confounded by char composition/gain (input-stats coarse 0.90, charfreq 1.00). Neural pop-inv (0.391) is far below these baselines.
- S2 removes coarse/charfreq confounds (baselines 0.10). Neural pop-inv remains 0.381 mean, but variance is high (0.185–0.513). Above chance in 4/5 runs. This is not explained by length/charfreq/gain stats. It may reflect noisy carry-through of order-sensitive input structure (full-order baseline 1.00 shows order info exists in input), but the neural decoder captures only a noisy fraction and fails to generalize reliably.

## 6. Did it survive neuron permutation?

Yes for population-invariant features by construction and by test.
- Mathematical invariance: `F(X) == F(P(X))` for population_invariant, max_abs_diff 0.0. Neuron-index differs (max_abs_diff 0.822). (`PERMUTATION_INVARIANCE_RESULTS.json`)
- Empirical S2 permutation control: neuron-index 1.000 -> 0.538 (degrades); population-invariant 0.900 -> 0.900 (unchanged).

## 7. Did it generalize across independent topologies?

**Not robustly.** Neuron-index collapses under Condition C (S2: 0.110, chance). Population-invariant retains above-chance mean (S2: 0.381) but with large run-to-run instability and a 0.445 gap below within-topology. 5 runs / 1 held-out topology per run is insufficient for a strong generalization claim.

## 8. Did temporal features contribute?

Temporal conv remained near chance in all Phase 12 condition-sets (S2 C pop-inv temporal_conv 0.087 ± 0.010; neuron-index 0.087). Temporal RNN not rerun (budget). No evidence of useful temporal contribution in this setup; not a proof of absence.

## 9. Input-statistics baseline performance

- S0: coarse/charfreq/full_order all 1.000 (trivial identification).
- S1: coarse 0.900, charfreq 1.000, full_order 1.000.
- S2: coarse 0.100, charfreq 0.100, full_order 1.000.

The neural decoder never exceeds the relevant input-statistics baseline; for S0/S1 it is far below.

## 10. Negative controls

| Control | Result | Expected | Verdict |
|---|---:|---:|---|
| Shuffled labels S1 (pop-inv, 100 reps) | 0.098 mean | ~0.10 | Pass |
| Shuffled labels S2 (pop-inv, 100 reps) | 0.105 mean | ~0.10 | Pass |
| Metadata-only (3-class) | 0.333 | 0.333 | Pass |
| Neuron-identity permutation (S2 neuron-index) | 1.000 -> 0.538 | degrade | Pass |
| Neuron-identity permutation (S2 pop-inv) | 0.900 -> 0.900 | unchanged | Pass |
| Math invariance (pop-inv) | diff 0.0 | equal | Pass |
| Leakage audit (forbidden obs fields / split disjointness) | 0 violations | none | Pass |

## 11. Phase 11 discrepancies reconciled

- **Metadata-only 0.333 vs 10-class chance 0.10:** Phase 11 used a 3-class toy set (`cat,dog,sun`, 30 samples) in `run_metadata_only_control()`; chance was 1/3. Reporting ambiguity, not a leak.
- **Permutation control pop-inv unpermuted 0.8625 vs main C held-out 0.506:** permutation control was a within-topology/same-mapping evaluation (single topology, 60/40 split), comparable to Phase 11 within-topology C (~0.922) and Phase 12 within-topology S0 C (0.912). It was not a held-out-topology result. Phase 11 report should have labeled scope more explicitly.

## 12. Actual sample counts

- Main matrix: 7 combos × 5 runs × 6 topologies × 10 stimuli × 20 trials = 42,000 simulation trials.
- Per run: 1,200 trials (800 train / 200 val / 200 test held-out).
- Held-out test per run: 200 trials (10 classes × 20).
- Controls: 2 shuffled-label experiments × 100 reps × (120 train + 80 test) neural evals; 1 permutation control (200 trials); metadata-only 30 samples; input-stats baselines no sim.
- Raw evidence: confusion matrices/per-class per run in `ENCODER_CONDITION_RESULTS.json`; compact summary in `RAW_PREDICTIONS_SUMMARY.json`.

## 13. Statistical uncertainty

- Run-level uncertainty is high for S2 C (std 0.127, range 0.185–0.513, n=5). The mean is above chance but the interval is wide.
- Only 1 held-out topology per run; topology is a major cluster.
- Trial-level bootstrap CIs are secondary (within-run) and can overstate precision.
- No family-wise multiple-comparison correction.
- 5 runs is below the 20-run target in the spec.

## 14. What could not be completed

- 20 independent runs / multiple held-out topologies per run (compute budget; 5 runs completed).
- Temporal RNN in main matrix.
- Full feature-family ablation (global/distributional/temporal/combined as separate families) beyond neuron_index vs population_invariant.
- Additional anagram stimulus families / composition-matched non-anagram sets beyond S1/S2.
- Per-trial raw prediction rows (compact equivalent provided).
- Formal family-wise multiple-comparison correction.

## 15. Phase 13 recommendations

1. Replicate S2 Condition C with >=20 runs and >=2 held-out topologies per run; preregister run-level CI stopping rule.
2. Test multiple anagram families and composition-matched sets to rule out set-specific artifact.
3. Decompose population-invariant features into total-activity-only vs distribution-shape-only vs temporal-summary-only to identify which component carries S2 signal.
4. Add an order-scrambled-within-trial control (if encoder emits sequential pulses, shuffle pulse order but keep same chars) to isolate order sensitivity.
5. Test whether S2 C signal survives when total input energy is explicitly normalized per trial.
6. If signal persists, test larger networks/topologies and stronger invariant readouts; if not, close the question.

## Reproduction

```bash
cd /home/user/neurocore
PYTHONPATH=. .venv/bin/python scripts/run_phase12_validation.py
PYTHONPATH=. .venv/bin/python -m pytest tests tests_neurocore -q
```

Artifacts: `artifacts/phase12/` (see manifest). Key files: `INITIAL_AUDIT.md`, `PREREGISTRATION.md`, `STIMULUS_DESIGN.md`, `INPUT_STATISTICS_BASELINE.json`, `ENCODER_CONDITION_RESULTS.json`, `POPULATION_FEATURE_RESULTS.json`, `PERMUTATION_INVARIANCE_RESULTS.json`, `TEMPORAL_ANALYSIS.json`, `TOPOLOGY_REPLICATION_RESULTS.json`, `NEGATIVE_CONTROL_RESULTS.json`, `STATISTICAL_ANALYSIS.md`, `LEAKAGE_AUDIT.md`, `COMPUTE_REPORT.md`, `LIMITATIONS.md`, `PHASE12_FINAL_REPORT.md`.

## Verdict

**Preliminary synthetic evidence (weak, unstable, non-robust)**

Why not "Not demonstrated": S2 Condition C population-invariant decoding is above chance in 4/5 runs (mean 0.381, chance 0.10) while coarse/charfreq input-statistics baselines are at chance by construction and controls pass. This suggests some order-related signal survives into population activity beyond coarse stimulus statistics.

Why not "Strong synthetic evidence": the effect is unstable (run range 0.185–0.513), far below within-topology (0.826), far below order-aware input-statistics baseline (1.000), based on 5 runs / 1 held-out topology per run, one anagram set, and no family-wise correction. Length was a confirmed major confound for S0. The result does not support robust topology-invariant representation learning.

Why not "Independent synthetic replication": replication depth is insufficient and no independent codebase/environment replication was performed.
