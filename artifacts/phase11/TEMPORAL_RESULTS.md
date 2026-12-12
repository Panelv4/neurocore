# Phase 11 Temporal Decoding Results

## Decoders evaluated

- `temporal_conv` (TemporalConvDecoder, small causal 1D conv, NumPy): included in main A/B/C runs, feature_mode=`spike_timing`, max_steps=64.
- `reservoir` (ReservoirDecoder, fixed random reservoir + linear readout, NumPy): included in main A/B/C runs, feature_mode=`spike_timing`.
- `temporal_rnn` (TemporalRNNDecoder): **not run in the main Phase 11 matrix** due to runtime budget; code exists and was previously tested in Phase 10/validation milestone. Omission documented (not a positive/negative result).

## Held-out topology results (mean ± std across 5 runs, chance 0.10)

| Condition | Feature set | temporal_conv | reservoir |
|---|---|---:|---:|
| A fixed_global | neuron_index | 0.097 ± 0.007 | 0.106 ± 0.007 |
| A fixed_global | population_invariant | 0.097 ± 0.007 | 0.106 ± 0.007 |
| B run_randomized_shared | neuron_index | 0.093 ± 0.016 | 0.100 ± 0.002 |
| B run_randomized_shared | population_invariant | 0.093 ± 0.016 | 0.100 ± 0.002 |
| C topology_randomized | neuron_index | 0.076 ± 0.025 | 0.099 ± 0.019 |
| C topology_randomized | population_invariant | 0.076 ± 0.025 | 0.099 ± 0.019 |

## Temporal-shuffle control

- temporal_conv (unshuffled): 0.100; temporally shuffled: 0.0875 (chance 0.10)
- softmax_static (unshuffled): 0.975; temporally shuffled: 0.975

**Interpretation:** The temporal-shuffle control is uninformative for temporal decoding because temporal models were already at chance. It does confirm static features are unaffected by temporal shuffling.

## Interpretation

Temporal decoders did not extract useful stimulus information in this setup, under any condition. This is consistent with Phase 10. Possible reasons (not proven): temporal binning/feature design is too coarse; simulation length/noise regime does not produce class-distinct temporal dynamics; models are too small; the task is dominated by static rate signatures. No claim of temporal representation is supported.
