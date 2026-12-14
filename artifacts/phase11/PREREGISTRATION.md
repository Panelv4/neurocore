# Phase 11 Preregistration

Date: 2026-12-11 (written before Condition B/C full evaluation runs)
Branch: `arena/e156fec1-neurocore`
Status: preregistered before blind/held-out Phase 11 evaluation runs.

## Primary question

Does stimulus decoding survive when the deterministic encoder shortcut (global fixed char-index -> neuron-index mapping) is removed, under controlled conditions?

## Conditions (independent, reproducible)

- **A: fixed_global** (baseline control). Encoding mode `fixed_global`, mapping seed fixed to 0. Expected to reproduce Phase 10-like high neuron-index decoding if pipeline is unchanged.
- **B: run_randomized_shared**. For each independent run, generate a fresh mapping seed (controller-only) and use it for all topologies/trials in that run. Mapping seed is not exposed to decoder/observations. Train/test split is within-run (held-out topologies). This tests whether decoding works when the fixed global signature is removed but a run-consistent mapping exists.
- **C: topology_randomized**. For each topology in a run, generate a fresh mapping seed (controller-only). Mapping seed not exposed. Train on some topologies, test on held-out topologies whose mappings were never seen during training. This tests representation generalization across topology-specific randomized mappings.

## Primary outcome

Held-out-topology accuracy (and balanced accuracy) for each condition/feature-set/decoder, compared against chance (1/n_stimuli) and negative controls.

## Secondary outcomes

- Within-topology accuracy (sanity/reference).
- Population-invariant feature decoding vs neuron-index decoding.
- Across-run stability (mean/std/min/max over independent runs).
- Negative-control outcomes (must be near chance for shuffled-label / random-input / metadata-only / permutation controls).

## Models/decoders (fixed before evaluation)

- random (chance floor)
- majority
- rate_centroid (nearest centroid)
- softmax_decoder (multinomial logistic regression)
- mlp_decoder (small 1-hidden-layer MLP, NumPy)
- temporal_conv_decoder (small causal 1D conv)
- reservoir_decoder (small fixed random reservoir + linear readout)
- reward_modulated_decoder (online reward-modulated readout)
- temporal_rnn_decoder (included in code; may be run only where runtime budget allows; omission will be reported)

No new decoder will be added to improve headline score. Hyperparameters fixed per decoder family before seeing Condition C blind results.

## Feature sets

- `neuron_index`: per-neuron rate/count vectors + aggregates (legacy; identity-preserving).
- `population_invariant`: permutation-invariant distributional summaries + aggregate temporal summaries (no per-neuron identity).
- `combined`: both (reported as secondary; not primary proof of topology-invariant representation).

## Controls (required)

1. Shuffled-label control (expected ~chance).
2. Random-input control (expected ~chance).
3. Metadata-only control (expected impossible/no leakage; if run, near chance or blocked).
4. Observation-permutation control (neuron identity permutation at observation level; neuron-index decoder should degrade; population-invariant should be unchanged).
5. Temporal-shuffle control (temporal structure disrupted; temporal decoders should degrade when signal depends on temporal structure).
6. Neuron-identity permutation control (same as 4, reported explicitly for C).
7. Mapping-only audit (demonstrate fixed_global creates stable neuron-index signature; randomized modes remove it).
8. Duplicate/leakage detection (no duplicate trial IDs across splits; no stimulus/label/mapping/seed leakage in exported observations).

## Stats / reporting

- Report accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrix.
- Report chance level.
- Report 95% bootstrap CIs (percentile bootstrap). Primary uncertainty is reported across independent runs/topologies (cluster = run or topology as specified). Trial-level bootstrap CIs are secondary and labeled as approximate.
- Report per-topology and per-run results.
- Report sample counts and effective cluster counts.
- Paired comparisons: within each run compare condition/model deltas on identical held-out topology test sets where applicable; report mean delta and bootstrap CI over runs.
- Multiple-comparison note: many model/condition comparisons are reported; treat isolated marginal gains cautiously (exploratory). Primary hypothesis is Condition B/C neuron-index vs chance and vs Condition A.

## Exclusion rules

- Exclude runs that fail integrity checks (leakage, duplicate IDs, missing splits, runtime error). Report all exclusions.
- Do not exclude runs because accuracy is low.
- Keep failed/negative results.

## Minimums (this environment)

- >=3 independent runs per condition (target 5 if runtime allows).
- >=6 topologies per run (4 train / 1 val / 1 test) for held-out-topology evaluation.
- >=10 stimuli.
- >=20 trials per stimulus per topology (200 per topology, 1200 per run) as the main run target; may scale down only with explicit disclosure.
- Fixed train/val/test topology split by index within run; no topology overlap.

## Interpretation criteria

- **Supports shortcut-dominated Phase 10 result**: Condition A high, Condition B and/or C neuron-index decoding near chance, and population-invariant also near chance/weak.
- **Supports genuine distributed representation (limited)**: Condition B and especially C remain materially above chance on held-out topologies under population-invariant (and/or neuron-index where mapping is shared) with negative controls near chance and no leakage.
- **Inconclusive**: high variance, controls fail, or effect sizes small/unstable relative to cluster uncertainty.

## Changes after preregistration

None allowed to hypotheses/primary outcome definitions after seeing blind results. Any exploratory analysis must be labeled exploratory.
