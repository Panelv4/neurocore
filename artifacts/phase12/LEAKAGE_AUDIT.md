# Phase 12 Leakage Audit

## Scope

Audit of label/metadata/mapping leakage for Phase 12 controlled-stimulus experiments. Builds on Phase 11 audit (`artifacts/phase11/LEAKAGE_AUDIT.md`).

## Code boundary checks (inherited, re-verified)

- Observation export goes through `neurocore.observation_gateway.gateway.export_observation()`; only allowlisted fields exported.
- FORBIDDEN_FIELDS includes stimulus/label/target/ground_truth/input_text/word/seed/trial_seed/mapping_seed/encoding_mode/config/encoder/connectivity/weights/rng/syn_*.
- `record_measurements()` does not emit mapping/label metadata.
- Decoder interfaces accept observation dicts (and labels only for training fit, as supervised target — standard; labels are controller-side ground truth, not present in observations).

## Phase 12-specific checks

| Check | Result | Evidence |
|---|---|---|
| Forbidden fields absent in exported observations | PASS | Runtime assertion in `run_condition_set()` checks every test observation for FORBIDDEN_FIELDS before evaluation. |
| Train/val/test trial IDs disjoint per run | PASS | Asserted per run (`train_ids`, `val_ids`, `test_ids` disjoint). |
| Mapping seed hidden from decoder | PASS | `mapping_seed`/`encoding_mode` stored in controller-side metadata only; blocked by gateway. |
| Input-statistics baseline labeled as diagnostic (not observation-side decoder) | PASS | `InputStatsDecoder` uses stimulus strings (controller-side) and is reported separately as `input_stats_*` baseline, not as a neural decoder. |
| Shuffled-label controls near chance | PASS | S1: 0.098 (chance 0.10, 100 reps). S2: 0.105 (chance 0.10, 100 reps). |
| Metadata-only control | PASS | 0.333 accuracy on 3-class control (chance 0.333). |
| Neuron-identity permutation (population_invariant) unchanged | PASS | 0.9 -> 0.9 (S2). |
| Neuron-identity permutation (neuron_index) degrades | PASS | 1.0 -> 0.5375 (S2). |
| Duplicate trial IDs across splits | PASS (by construction/assertion) | Disjointness asserted; deterministic ID scheme includes topo/mapping/stim/rep. |

## Phase 11 discrepancy reconciliation

1. **Metadata-only accuracy 0.333 vs 10-class chance 0.10**: Phase 11 metadata-only control used a 3-class toy set (`['cat','dog','sun']`, 30 samples, 21/9 split) in `run_phase11_validation.py:run_metadata_only_control()`. Chance is 1/3 = 0.333. This was a provenance/class-count mismatch in reporting, not a leak. Phase 12 documents it explicitly.
2. **Permutation control population_invariant unpermuted 0.8625 vs Condition C main 0.693 (A) / 0.506 (C held-out)**: Phase 11 permutation control was run on a single topology/config with within-topology train/test split (same mapping, same topology). It is comparable to within-topology Condition C (0.922 ± 0.024 in Phase 11; 0.826-0.912 in Phase 12 depending on set), not to held-out-topology C. The Phase 11 report did not label this scope clearly enough.

## Remaining risks

- S2 anagram stimuli are distinguishable by order-sensitive encoder behavior (by design). This is not a leak; it is the signal under test.
- Input-statistics `full_order` baseline uses per-position character ordinals (controller-side diagnostic). It correctly achieves 100% on anagrams, demonstrating that order information exists in inputs. It must not be described as an observation-side decoder.
- Population-invariant features include total spike count / rate distribution stats that can reflect total input drive (length/gain confound). This is a measurement confound, not a forbidden-field leak; Phase 12 addresses it with controlled stimulus sets.
