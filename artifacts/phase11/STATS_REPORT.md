# Phase 11 Statistics Report

## Design (executed)

- 10-class stimulus decoding (chance = 0.10)
- 5 independent runs per condition (A/B/C)
- 6 topologies per run, split 4 train / 1 val / 1 test (held-out topology)
- 20 trials per stimulus per topology = 200 trials/topology = 1,200 trials/run
- Held-out test set: 200 trials per run (1 topology × 10 stimuli × 20)
- Total unique simulation trials: 18,000

## Primary uncertainty

Primary uncertainty is reported as **run-level mean ± std** across 5 independent runs (cluster = run). This captures topology/mapping/training variability at the run level. Effective cluster count is small (n=5), so intervals are approximate.

Trial-level 95% bootstrap CIs were also computed per run (200 bootstrap resamples, percentile method) and stored in per-condition JSON files. These are **secondary/approximate** because trials within a topology share structure.

## Paired comparisons (run-level bootstrap, 2000 resamples)

Softmax held-out accuracy deltas (positive = first condition higher):

| Feature set | Comparison | Mean delta | 95% CI (run bootstrap) |
|---|---|---:|---:|
| neuron_index | A - B | -0.021 | [-0.045, +0.002] |
| neuron_index | A - C | +0.721 | [+0.685, +0.753] |
| neuron_index | B - C | +0.742 | [+0.695, +0.778] |
| population_invariant | A - B | -0.248 | [-0.303, -0.202] |
| population_invariant | A - C | +0.187 | [+0.092, +0.283] |
| population_invariant | B - C | +0.435 | [+0.318, +0.533] |

Interpretation:
- Neuron-index A vs B is near-zero (B slightly higher), confirming B does not break decoding when mapping is consistent.
- Neuron-index A/B vs C is a very large drop (~0.72-0.74), with CI far above 0.
- Population-invariant B > A (B's consistent random mapping produces more decodable aggregate dynamics than fixed mapping in this setup).
- Population-invariant B/C vs A? C is lower than B by 0.435 and lower than A by 0.187; C remains above chance but degraded.

## Multiple-comparison note

Many model/feature-set/condition combinations were evaluated. The preregistered primary comparisons are: Condition C vs A/B for neuron-index and population-invariant softmax/MLP on held-out topologies. Other comparisons are exploratory. No family-wise error correction was applied; interpret marginal differences cautiously.

## Per-class / confusion matrices

Per-class precision/recall/F1 and confusion matrices are stored in each condition result JSON under `runs[*].heldout[feature_set][model]`.

## Descriptive summary (held-out topology, softmax)

| Condition | Feature set | Mean acc | Std | Run accuracies |
|---|---|---:|---:|---|
| A fixed_global | neuron_index | 0.978 | 0.020 | [0.995, 0.988, 0.955, 0.953, 0.998] |
| A fixed_global | population_invariant | 0.693 | 0.042 | [0.715, 0.690, 0.625, 0.753, 0.683] |
| B run_randomized_shared | neuron_index | 0.998 | 0.002 | [0.995, 0.998, 1.000, 1.000, 1.000] |
| B run_randomized_shared | population_invariant | 0.940 | 0.031 | [0.948, 0.955, 0.945, 0.973, 0.883] |
| C topology_randomized | neuron_index | 0.257 | 0.040 | [0.215, 0.235, 0.330, 0.265, 0.238] |
| C topology_randomized | population_invariant | 0.506 | 0.079 | [0.495, 0.583, 0.498, 0.585, 0.368] |
