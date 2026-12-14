# Phase 11 Topology Generalization

## Design

- 10 stimuli (`cat,dog,sun,car,tree,book,fish,bird,hand,rain`), chance = 0.10.
- 6 topologies per run: 4 train / 1 validation / 1 test (held-out topology).
- 20 trials per stimulus per topology (200 trials/topology; 800 train, 200 val, 400 test per run including val+test counts as reported; held-out test = 200).
- 5 independent runs per condition.
- Same network size (80e/20i), duration (300 ms), dt (1 ms), model (LIF), noise (0.8), modality (extracellular_sim), decoder hyperparameters across conditions.

## Condition A — fixed_global (shortcut baseline)

Held-out topology (neuron_index): softmax 0.978 ± 0.020, rate_centroid 0.948 ± 0.028, MLP 0.899 ± 0.063, reward_modulated 0.839 ± 0.053. (mean ± std across 5 runs)

Held-out topology (population_invariant): softmax 0.693 ± 0.042, MLP 0.510 ± 0.062, centroid 0.284 ± 0.037.

**Interpretation:** Reproduces Phase 10 pattern. Neuron-index features decode near-perfectly. Population-invariant features are above chance but much weaker.

## Condition B — run_randomized_shared mapping

Held-out topology (neuron_index): softmax 0.998 ± 0.002, MLP 0.989 ± 0.006, centroid 0.987 ± 0.010, reward_modulated 0.948 ± 0.006.

Held-out topology (population_invariant): softmax 0.940 ± 0.031, MLP 0.772 ± 0.054, centroid 0.388 ± 0.031.

**Interpretation:** Removing the fixed global char-index formula does NOT break decoding when the random mapping is shared across train/test topologies within the run. The decoder learns the run-specific mapping. This means the shortcut is mapping consistency, not the specific formula.

## Condition C — topology_randomized mapping (key test)

Held-out topology (neuron_index): softmax 0.257 ± 0.040, MLP 0.184 ± 0.057, centroid 0.160 ± 0.071, reward_modulated 0.147 ± 0.035.

Held-out topology (population_invariant): softmax 0.506 ± 0.079, MLP 0.328 ± 0.054, centroid 0.181 ± 0.022, reward_modulated 0.248 ± 0.072.

Held-out topology (combined): softmax 0.335 ± 0.041, MLP 0.279 ± 0.078.

Within-topology reference (same mapping, Condition C): neuron_index softmax 0.998 ± 0.002; population_invariant softmax 0.922 ± 0.024.

**Interpretation:** This is the decisive result. When each topology has a different random mapping, neuron-index decoders collapse on held-out topologies (0.257 vs 0.998 within-topology). Population-invariant decoders also drop sharply (0.506 held-out vs 0.922 within-topology) but retain partial above-chance signal. The gap proves the mapping-specific shortcut dominates; the residual population-invariant signal is real but limited and not stable enough for strong claims.

## Paired run-level deltas (softmax, held-out)

| Feature set | A - C mean delta | 95% bootstrap CI (runs) | B - C mean delta | 95% bootstrap CI |
|---|---:|---:|---:|---:|
| neuron_index | +0.721 | [+0.685, +0.753] | +0.742 | [+0.695, +0.778] |
| population_invariant | +0.187 | [+0.092, +0.283] | +0.435 | [+0.318, +0.533] |

(Positive = first condition higher. Bootstrap over 5 run pairs; approximate.)

## Verdict

Topology generalization in Phase 10 was shortcut-dominated. Condition C shows neuron-index generalization fails under topology-randomized mappings. Population-invariant features show limited above-chance generalization but do not rescue the original strong claim.
