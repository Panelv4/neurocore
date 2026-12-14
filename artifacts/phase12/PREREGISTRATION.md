# Phase 12 Preregistration

Date: 2026-12-11 (written before Phase 12 confirmatory controlled-stimulus runs)  
Branch: `arena/e156fec1-neurocore`  
Commit baseline: `53e24c0` (Phase 11)

## Primary question

Does Condition C (topology-randomized encoder mapping) population-invariant decoding above chance survive when simple stimulus statistics (length, character composition/frequency, total input gain) are controlled?

## Hypotheses

- **H0 (shortcut/statistics explanation):** Above-chance Condition C population-invariant decoding is explained by simple stimulus statistics (especially length-driven total input energy and char-gain/composition differences) that propagate into population activity. When these are controlled, decoding drops to near chance.
- **H1 (residual population signal):** Some above-chance decoding survives length and char-frequency/composition controls, indicating stimulus-related information in simulated population dynamics beyond the identified simple statistics.
- **H2 (inconclusive):** Results are unstable/underpowered/confounded.

## Stimulus sets (fixed before confirmatory runs)

- **S0_original** (reference): `cat,dog,sun,car,tree,book,fish,bird,hand,rain` (Phase 11; length mixed 3/4).
- **S1_length_matched**: `bark,clam,dune,frog,hawk,limp,nest,pond,reef,swim` (all length 4; char composition differs; sum_gain varies 2.52–3.72).
- **S2_anagram_order**: `tops,stop,pots,opts,post,spot,ptos,tpos,opst,sotp` (all same length 4, same char multiset {o,p,s,t}, same sum_gain 2.96, same char frequency; only order differs).
- **S3_length_matched_alt** (optional if runtime allows): second length-matched set for replication.

All sets: 10 classes, balanced (20 trials/stimulus/topology unless noted).

## Conditions

- Condition A: `fixed_global` (reference)
- Condition B: `run_randomized_shared` (reference)
- Condition C: `topology_randomized` (primary)

## Primary outcome

Held-out-topology accuracy and balanced accuracy for population-invariant softmax (primary model) under Condition C on S1_length_matched and S2_anagram_order, compared to:
- chance (0.10)
- shuffled-label control
- input-statistics-only baseline on the same stimulus set
- original S0 result

## Secondary outcomes

- Neuron-index and combined feature-set results.
- Other decoders (rate_centroid, MLP, temporal_conv, reservoir, reward_modulated).
- Conditions A/B on controlled sets (reference).
- Within-topology vs held-out-topology gap.
- Permutation invariance mathematical property.

## Planned comparisons (pre-registered)

1. S0 Condition C population-invariant vs S1 Condition C population-invariant (length confound removed).
2. S1 neural decoder vs S1 input-statistics-only baseline.
3. S2 neural decoder vs S2 input-statistics-only baseline (input-stats baseline should be chance for pure anagrams because char-freq/gain/length are identical).
4. S2 Condition C within-topology vs held-out-topology.
5. Neuron-index vs population-invariant under C for each set.

## Negative controls

1. Shuffled-label control (per stimulus set).
2. Random-input control.
3. Metadata-only control.
4. Neuron-identity permutation control.
5. Temporal shuffle control.
6. Input-statistics-only baseline (no neural simulation).
7. Duplicate-trial detection.
8. Mapping-only leakage audit.
9. Label-independent feature control (features computed on observations with labels removed/shuffled at source; sanity check).

## Exclusion criteria

- Runs with leakage (forbidden obs fields), duplicate IDs across splits, or runtime errors: exclude and report.
- No exclusion based on accuracy.

## Statistics

- Accuracy, balanced accuracy, per-class precision/recall/F1, confusion matrix.
- 95% bootstrap CIs (trial-level, approximate) per run; run-level mean/std/min/max as primary cluster uncertainty.
- Paired run-level deltas with bootstrap CI where feasible.
- Topology and run treated as clustering dimensions; n_runs reported.
- Chance = 1/n_classes.

## Minimums (feasible in this environment)

- >=5 independent runs per primary condition/set (target 8 for S1/S2 Condition C if runtime allows).
- >=6 topologies per run (4 train / 1 val / 1 test), or 8 if runtime allows.
- 10 classes, 20 trials/stimulus/topology.
- Full existing test suite passes before commit.

## Stopping/limitations rule

If runtime/budget prevents larger replication, complete S0 reference check, S1, S2, input-statistics baselines, and controls; document incomplete items explicitly.

## Interpretation

- **Shortcut confirmed**: S1/S2 Condition C population-invariant decoding falls to near chance or matches only what input-statistics baseline explains.
- **Residual signal**: S1 and especially S2 remain above chance under Condition C with controls passing and input-statistics baseline near chance.
- **Inconclusive**: unstable across runs, underpowered, or controls ambiguous.
