# NeuroCore Scientific Requirements

Date: 2026-12-11

## Core scientific/engineering requirements

1. **Separation of systems**
   - Neural simulator, measurement/observation layer, AI decoder, and experiment controller must be separate modules/interfaces.
   - Decoder receives only observation payloads exported by the gateway.
   - Controller owns ground-truth labels and reveals them only after prediction for feedback/evaluation.

2. **No leakage / no cheating**
   - Observation payloads must not contain: stimulus label, original input text/encoding, trial seed, simulator config internals beyond allowed measurement metadata, synaptic weights, connectivity graph, membrane/synaptic state when modality disallows it.
   - Automated tests must check forbidden fields.

3. **Meaningful dynamics (not lookup table)**
   - Simulator must use neuron/synapse dynamics (LIF/ALIF or justified alternative) with time evolution.
   - Same stimulus must not produce identical activity every time under controlled variability.
   - Same stimulus should produce related but variable trials; different stimuli should differ on average under controlled conditions.

4. **Measurement realism and labeling**
   - Every measurement profile must declare what is observable/non-observable, sampling, noise/limits, and whether derived.
   - Synthetic/derived proxies must be labeled as such.
   - No claim that simulated EEG/LFP-like proxy equals human EEG or gives neuron-level access.

5. **Linguistic input boundary**
   - Simulator may encode linguistic inputs internally (letters/words/sequences/sentences).
   - Decoder must never receive raw input or encoding representation.

6. **Learning and evaluation honesty**
   - Include baselines: random, majority, rate/feature centroid, supervised softmax.
   - Include reward-modulated feedback decoder.
   - Compare under same observation data/splits.
   - Do not claim reward-based superiority without evidence.
   - Within-config evaluation is not cross-config generalisation.
   - Held-out config evaluation required for stronger generalisation claims.

7. **Reproducibility and provenance**
   - Record config, seeds, modality, stimuli, evaluation mode, trial records, predictions/metrics, timestamps, versions.
   - Use deterministic seeds where possible.
   - Save immutable/versioned JSON records; do not silently overwrite imported datasets with different content.

8. **Safety/scope**
   - Synthetic simulation only. No human subjects, no human EEG, no invasive interfaces, no medical claims.
   - No mind-reading claims.
   - Local-only data handling.

## Implemented status (2026-12-11 prototype)

- Implemented: LIF/ALIF simulator, gateway, 3 modality profiles, 5 decoders, reward loop, within/held-out config modes, JSON+SHA256 dataset storage, local API/UI, automated tests.
- Partial: deterministic replay (basic seed test), visualization (actual simulation data via API; no browser screenshot proof), dataset train/val/test packaging (manifest+records exist but no separate split-file workflow).
- Not implemented: Brian2/NEST backend, synaptic plasticity in simulator, large-scale benchmarks, real-data adapters, full UI workflow for every dataset split/replay action.
