# Phase 11 Population / Permutation-Invariant Feature Analysis

## Definition

`feature_set="population_invariant"` (implemented in `neurocore/decoder/base.py`, `extract_observation_features`) removes per-neuron identity from static feature vectors.

Included (permutation-invariant / aggregate):
- Sorted/distributional summaries of per-neuron mean firing rates: mean, std, min, max, median, 10 quantiles (0..1), 10-bin histogram (density-normalized).
- Total spike count and sparsity (fraction of neurons with count>0).
- Excitatory/inhibitory mean rates (2 values; type-level aggregate, not stimulus-mapping identity).
- Population-rate temporal summary: mean/std/min/max + 10 temporal bin means.
- LFP-proxy temporal summary: mean/std/min/max + 10 temporal bin means.
- Membrane distributional summary when membrane is present.

Excluded (neuron-identity-preserving):
- Raw per-neuron firing-rate vector in neuron order.
- Raw per-neuron spike-count vector in neuron order.
- Any neuron-index-aligned temporal membrane trace.

## Why this matters

Phase 10 neuron-index features can exploit a fixed encoder mapping (S1): the same stimulus activates the same neuron indices. A permutation-invariant representation should not depend on which neuron index is active, only on population-level statistics.

## Control confirmation

Observation-permutation control (Condition C-like data, softmax):
- neuron_index: 1.000 unpermuted -> 0.475 permuted (degrades)
- population_invariant: 0.8625 unpermuted -> 0.8625 permuted (unchanged)

This confirms the population_invariant feature path is invariant to neuron identity permutation (as implemented).

## Results (held-out topology, mean ± std across 5 runs, chance 0.10)

| Condition | Softmax neuron_index | Softmax population_invariant | MLP neuron_index | MLP population_invariant |
|---|---:|---:|---:|---:|
| A fixed_global | 0.978 ± 0.020 | 0.693 ± 0.042 | 0.899 ± 0.063 | 0.510 ± 0.062 |
| B run_randomized_shared | 0.998 ± 0.002 | 0.940 ± 0.031 | 0.989 ± 0.006 | 0.772 ± 0.054 |
| C topology_randomized | 0.257 ± 0.040 | 0.506 ± 0.079 | 0.184 ± 0.057 | 0.328 ± 0.054 |

## Interpretation

- In A/B, neuron-index features dominate. Population-invariant features are also above chance (strongly in B), indicating aggregate response statistics carry stimulus information when the mapping is consistent across train/test.
- In C, neuron-index features collapse (near chance/weak). Population-invariant features remain above chance (softmax 0.506, ~5x chance) but are substantially below A/B and variable across runs (0.368–0.585).
- The C result means there is *some* population-level stimulus signal that survives topology-randomized mapping, but it is not a strong stable representation under this setup. It does **not** validate the original Phase 10 near-perfect generalization claim.
- Combined features (neuron_index + population_invariant) do not rescue C (softmax 0.335), consistent with neuron-index features becoming misleading when mapping is topology-specific.

## Limitations

- The population-invariant feature set is a simple baseline summary (quantiles/histograms/temporal bin means), not an exhaustive invariant representation.
- It includes temporal summaries of population rate/LFP (aggregate, not neuron-identity), so it is not purely "rate distribution only".
- Higher-capacity invariant architectures were not tested (no torch/sklearn in sandbox); results are bounded by the implemented feature family.
