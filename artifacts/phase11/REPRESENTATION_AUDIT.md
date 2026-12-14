# Phase 11 Representation Audit

## Question

Does the observed decoding reflect a genuine stimulus representation that generalizes across topology/mapping changes, or a shortcut tied to the encoder's neuron-index mapping?

## Representation pathway inspected

1. **Encoder output (input-layer pattern)**: `LinguisticEncoder.encode()` produces a `(n_input_neurons, n_steps)` current pattern. In fixed_global mode, character indices are deterministic (`ord(ch)%n`, plus two deterministic offsets) and the projection matrix is seeded by config seed. In randomized modes, char-index assignment is permuted per mapping seed; projection is still seeded by config seed.
2. **Network response**: encoded current injected into first `n_input` excitatory neurons for 50 ms; LIF/ALIF recurrent dynamics produce spikes/rates/LFP proxy.
3. **Measurement/gateway**: only allowlisted observation fields exported; no stimulus/label/mapping/seed/config/connectivity.
4. **Decoder features**:
   - `neuron_index`: per-neuron firing-rate/count vectors (identity-preserving) + aggregates. Sensitive to which neuron index carries signal.
   - `population_invariant`: sorted/distributional summaries (quantiles/histogram/moments), aggregate temporal summaries, total/sparsity. Destroys neuron identity.

## Evidence

### Mapping audit (direct)

- Fixed_global mean top-5 input-neuron overlap across different config seeds: **4.2/5** (same stimulus, different projection seed) — confirms stable structural char-index signature.
- Run-randomized mean top-5 overlap across runs: **1.2/5**.
- Topology-randomized mean top-5 overlap across topologies: **1.4/5**.

Interpretation: the fixed_global encoder creates a stable neuron-index signature. Randomized modes remove it.

### Within-topology vs held-out topology (Condition C, the decisive test)

| Model | Feature set | Within-topology (same mapping) | Held-out topology (different mapping) |
|---|---|---:|---:|
| softmax | neuron_index | 0.998 ± 0.002 | 0.257 ± 0.040 |
| MLP | neuron_index | 0.994 ± 0.003 | 0.184 ± 0.057 |
| rate_centroid | neuron_index | 0.988 ± 0.008 | 0.160 ± 0.071 |
| softmax | population_invariant | 0.922 ± 0.024 | 0.506 ± 0.079 |
| MLP | population_invariant | 0.773 ± 0.030 | 0.328 ± 0.054 |

(Mean ± std across 5 independent runs; 10 stimuli, chance=0.10; held-out topology test n=400 per run.)

Interpretation: neuron-index decoding is near-perfect when train/test share a mapping but collapses when mapping changes across topologies. This is direct evidence that neuron-index decoding relies on mapping consistency (shortcut), not a topology-invariant representation.

### Population-invariant features

Population-invariant softmax retains above-chance signal in Condition C (0.506 mean, range 0.368–0.585 across 5 runs), but far below Condition A/B (>0.94). This suggests some aggregate/distributional stimulus information exists in the simulated responses, but it is weaker, less stable, and not sufficient for strong generalization across topology-randomized mappings.

### Condition B

Condition B (run-randomized shared mapping) remains near-perfect for neuron-index decoders (softmax 0.998). This shows the shortcut is not the specific `ord(ch)` formula alone; it is any consistent stimulus->neuron mapping shared by train and test. Randomizing the mapping per run is insufficient if the same mapping is reused across train/test topologies within that run.

## Conclusion

The Phase 10 high held-out-topology accuracy is explained primarily by a consistent encoder neuron-index mapping (S1) that survives topology changes because the mapping was global/fixed. When the mapping is randomized per topology (Condition C), neuron-index generalization collapses. There is limited above-chance population-level signal, but it does not support a claim of strong, stable, topology-invariant stimulus representation.
