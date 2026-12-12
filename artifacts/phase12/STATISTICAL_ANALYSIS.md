# Phase 12 Statistical Analysis

## Design

- Stimulus sets: S0 original (length-mixed), S1 length-matched (4 chars), S2 anagram-order (same chars/gain/freq, order differs)
- Conditions: A fixed_global, B run_randomized_shared, C topology_randomized
- 5 independent runs per condition/set (seed0 per combo recorded in CONFIG_SNAPSHOT)
- 6 topologies/run: 4 train / 1 val / 1 held-out test
- 20 trials/stimulus/topology = 200/topology = 1200/run
- 10 classes; chance = 0.10
- Primary readout: held-out-topology accuracy / balanced accuracy, population-invariant softmax under Condition C
- Uncertainty: run-level mean ± std (n=5 runs, primary). Trial-level bootstrap CIs per run stored in ENCODER_CONDITION_RESULTS.json (secondary, approximate).

## Input-statistics baseline (diagnostic, no neural sim)

| Set | coarse (6 dims) | charfreq (+26 dims) | full_order (+pos ordinals) | Interpretation |
|---|---:|---:|---:|---|
| S0 original | 1.000 | 1.000 | 1.000 | Fully identifiable by trivial stats (length/gain/charfreq). |
| S1 length-matched | 0.900 | 1.000 | 1.000 | Length controlled but char composition/gain still identifies. |
| S2 anagram-order | 0.100 | 0.100 | 1.000 | Coarse/charfreq at chance by construction; only order-sensitive stats identify. |

**Interpretation:** S0 and S1 are confounded by simple stimulus statistics. S2 removes coarse/charfreq confounds (baseline chance) while preserving order information (full-order baseline 100%).

## Main neural results (held-out topology, mean ± std across 5 runs)

### Condition C (primary)

| Set | Pop-inv softmax | Pop-inv MLP | Neuron-index softmax | Neuron-index MLP |
|---|---:|---:|---:|---:|
| S0 original | 0.520 ± 0.094 | 0.383 ± 0.057 | 0.267 ± 0.051 | 0.189 ± 0.037 |
| S1 length-matched | 0.391 ± 0.080 | 0.259 ± 0.043 | 0.162 ± 0.051 | 0.138 ± 0.042 |
| S2 anagram-order | 0.381 ± 0.127 | 0.204 ± 0.073 | 0.110 ± 0.069 | 0.099 ± 0.034 |

Per-run S2 C pop-inv softmax: [0.455, 0.513, 0.185, 0.278, 0.473] (high variance; min near 0.185).

### Condition A/B reference

| Set | Cond | Pop-inv softmax | Neuron-index softmax |
|---|---|---:|---:|
| S1 length-matched | A fixed | 0.696 ± 0.016 | 0.964 ± 0.015 |
| S1 length-matched | B shared | 0.941 ± 0.027 | 1.000 ± 0.000 |
| S1 length-matched | C topo-rand | 0.391 ± 0.080 | 0.162 ± 0.051 |
| S2 anagram-order | A fixed | 0.483 ± 0.031 | 0.968 ± 0.015 |
| S2 anagram-order | B shared | 0.894 ± 0.065 | 1.000 ± 0.001 |
| S2 anagram-order | C topo-rand | 0.381 ± 0.127 | 0.110 ± 0.069 |

## Within-topology vs held-out (generalization gap)

| Set/Cond | Feature | Within-topology | Held-out topology | Gap |
|---|---|---:|---:|---:|
| S0 C | pop-inv softmax | 0.912 ± 0.019 | 0.520 ± 0.094 | 0.392 |
| S0 C | neuron-index softmax | 0.999 ± 0.002 | 0.267 ± 0.051 | 0.732 |
| S1 C | pop-inv softmax | 0.885 ± 0.016 | 0.391 ± 0.080 | 0.494 |
| S1 C | neuron-index softmax | 0.995 ± 0.003 | 0.162 ± 0.051 | 0.833 |
| S2 C | pop-inv softmax | 0.826 ± 0.022 | 0.381 ± 0.127 | 0.445 |
| S2 C | neuron-index softmax | 0.986 ± 0.013 | 0.110 ± 0.069 | 0.876 |

## S0 length-confound decomposition (Phase 11, confirmed)

Phase 11 Condition C population-invariant softmax confusion matrices (5 runs): cross-length-group errors were 2.0%, 0.5%, 0.5%, 1.8%, 3.0% of 400 test trials per run. The model almost perfectly separated 3-char vs 4-char stimuli; most remaining errors were within-length. This confirms length as a dominant confound in S0.

## Negative controls

| Control | Result | Chance | Pass |
|---|---:|---:|---|
| Shuffled labels S1 (pop-inv, 100 reps) | 0.098 ± 0.065 | 0.10 | Yes |
| Shuffled labels S2 (pop-inv, 100 reps) | 0.105 ± 0.061 | 0.10 | Yes |
| Neuron-identity permutation S2 neuron_index | 1.000 -> 0.538 | 0.10 | Degrades (expected) |
| Neuron-identity permutation S2 pop-inv | 0.900 -> 0.900 | 0.10 | Invariant (expected) |
| Mathematical invariance (pop-inv) | max_abs_diff = 0.0 | exact | Yes |
| Metadata-only (3-class) | 0.333 | 0.333 | Yes |

## Effect interpretation

- **Length confound is real:** S0 C pop-inv 0.520 drops to S1 C 0.391 when length is matched (-0.129). S0 cross-length confusion errors were ~0.5-3%.
- **Residual above-chance signal in S2 C:** 0.381 mean, but unstable (0.185-0.513). Above chance in 4/5 runs, near chance in 1/5. Not explainable by coarse/charfreq input stats (those baselines are 0.10 on S2 by construction). Explainable by order-sensitive input information (full-order baseline 1.000) — but the neural decoder captures only a noisy fraction and does not generalize reliably across topologies.
- **Neuron-index shortcut remains:** collapses to chance under C for anagrams (0.110). Within-topology near-perfect.
- **No strong topology-invariant claim supported.** S2 C pop-inv is above chance on average but high-variance and far below within-topology.

## Multiple-comparison note

Primary preregistered comparison: S2 Condition C pop-inv softmax held-out vs chance and vs input-stats coarse/charfreq baseline. Other comparisons exploratory. No family-wise correction applied.
