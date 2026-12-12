# Phase 11 Ablation / Feature-Set Comparison

Phase 11 primary ablation is the preregistered **feature-set comparison** (neuron_index vs population_invariant vs combined) across Conditions A/B/C. This directly tests whether decoding depends on neuron identity.

## Held-out topology accuracy (softmax, mean ± std over 5 runs, chance 0.10)

| Condition | neuron_index | population_invariant | combined |
|---|---:|---:|---:|
| A fixed_global | 0.978 ± 0.020 | 0.693 ± 0.042 | 0.968 ± 0.034 |
| B run_randomized_shared | 0.998 ± 0.002 | 0.940 ± 0.031 | 0.998 ± 0.002 |
| C topology_randomized | 0.257 ± 0.040 | 0.506 ± 0.079 | 0.335 ± 0.041 |

## Held-out topology accuracy (MLP)

| Condition | neuron_index | population_invariant | combined |
|---|---:|---:|---:|
| A fixed_global | 0.899 ± 0.063 | 0.510 ± 0.062 | 0.918 ± 0.049 |
| B run_randomized_shared | 0.989 ± 0.006 | 0.772 ± 0.054 | 0.987 ± 0.009 |
| C topology_randomized | 0.184 ± 0.057 | 0.328 ± 0.054 | 0.279 ± 0.078 |

## Additional ablation-style controls

- **Observation/neuron-identity permutation** (see `NEGATIVE_CONTROLS.md`): neuron_index degrades 1.0 -> 0.475; population_invariant unchanged 0.8625 -> 0.8625.
- **Temporal shuffle**: static softmax unchanged; temporal conv already at chance.
- **Random input / shuffled labels / metadata-only**: near chance.

## Not run (documented)

- Full modality ablation matrix (spike_timing/rate/population/LFP/membrane/combined) from Phase 10 was not rerun in Phase 11 to conserve runtime budget. Phase 10 ablation artifacts remain in `artifacts/large_scale_validation/ABLATION_RESULTS.json`. Phase 11 focused on the preregistered encoder-shortcut question.

## Interpretation

Neuron-index features are sufficient for near-perfect decoding when mapping is consistent (A/B) but fail to generalize when mapping is topology-randomized (C). Population-invariant features retain partial above-chance information in C but are much weaker. Combined features do not solve C and can be worse than population-only because they include misleading neuron-identity channels.
