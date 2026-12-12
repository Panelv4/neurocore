# Phase 11 Leakage Audit

## Scope

Audit of data/control-flow leakage risks for Phase 11 condition comparisons (A/B/C), including encoder mapping information, labels, seeds, and split integrity.

## Static/code checks

| Check | Result | Evidence |
|---|---|---|
| Decoder receives only observation dicts from gateway | PASS | `run_condition()` generates observations via `export_observation()`; decoders called with obs dicts only. |
| Gateway allowlist excludes stimulus/label/seed/mapping | PASS | `neurocore/observation_gateway/gateway.py` ALLOWED_OBSERVATION_FIELDS contains only measurement/metadata-safe fields; FORBIDDEN_FIELDS includes `stimulus`, `stimulus_label`, `label`, `target`, `ground_truth`, `input_text`, `word`, `seed`, `trial_seed`, `config`, `encoder`, weights/connectivity/rng, and Phase 11 additions `mapping_seed`, `encoding_mode`. |
| Mapping seed stored controller-side only | PASS | `mapping_seed`/`encoding_mode` stored in `StimulusConfig` and `TrialResult.metadata` (controller-side). Not in allowlist; recorder does not emit them; gateway blocks them. |
| TrialResult metadata not exported | PASS | `record_measurements()` exports measurement fields only; gateway does not copy metadata. |
| Train/test topology disjointness | PASS | Per-run split uses disjoint topology index sets (`train_idx`, `val_idx`, `test_idx`); assertions enforce disjoint trial IDs. |
| No duplicate trial IDs across splits | PASS | `duplicate_leakage` control: 0 duplicate prediction rows across scanned heldout predictions (148,320 rows scanned). |
| No label leakage through file names | PASS | Script uses in-memory trial IDs (`topo{...}_ms{...}_s{si}_r{rep}`) and never passes labels to decoders except as training targets in `fit()`. |
| Mapping-only shortcut (S1) documented | PASS (risk confirmed) | Mapping audit shows fixed_global mean top-5 overlap 4.2/5 across config seeds; randomized modes 1.2-1.4/5. |

## Runtime assertions

The Phase 11 script asserts:
- no forbidden field present in exported observations (checked per observation during generation and before held-out evaluation);
- train/val/test trial ID sets are disjoint per run.

## Remaining risks

- **S1 (confirmed, by design for Condition A)**: fixed_global deterministic char-index mapping leaks stimulus identity through neuron-indexed responses. This is the shortcut under test, not an accidental pipeline leak.
- **Condition B shares mapping across train/test topologies within a run**. This is intentional for Condition B; it means B is not a topology-generalization test of mapping independence.
- **Population-invariant features** are permutation-invariant over neuron identity but still include aggregate temporal summaries; they are not "no information" features.
- **Controller-side dataset files** contain labels/seeds/configs by design (needed for scoring/reproducibility). These are not decoder inputs.
- **Randomized mapping seeds** are deterministic from run/topology seeds and recorded in manifests/results. They must remain controller-side; they are not passed to gateway/decoder.

## Verdict

No decoder-visible label/seed/mapping leak was detected in the observation path. The major remaining issue is the known encoder mapping shortcut (S1), which Phase 11 measures rather than hides.
