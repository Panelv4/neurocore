# NeuroCore Experiment Protocol

Date: 2026-12-11  
Status: prototype protocol

## Goal

Evaluate whether an independent decoder can learn to predict linguistic stimuli from hidden-simulator neural observations, under strict no-leakage and honest evaluation rules.

## Systems and roles

- **Simulator (hidden):** generates neural activity from linguistic stimulus. Knows stimulus and internal state.
- **Observation gateway:** exports only modality-allowed measurements. Removes forbidden fields.
- **Decoder:** receives observations only; outputs prediction + confidence. No stimulus/labels/internals before prediction.
- **Experiment controller:** runs trial sequence, collects prediction, reveals ground truth after prediction, applies feedback/metrics, stores records.

## Standard trial flow

1. Controller selects stimulus and trial seed (not exposed to decoder).
2. Simulator runs network dynamics for configured duration.
3. Gateway exports observation for selected modality.
4. Decoder predicts label from observation only.
5. Controller compares prediction to ground truth.
6. Controller logs outcome; for reward-modulated decoder, sends reward/label feedback after prediction.
7. Record is saved (config, seeds, modality, observation summary/features as configured, prediction, label, metrics).

## Evaluation modes

### Within-config (`within_config`)
- Train and test use the same network config but different trial seeds.
- Purpose: within-distribution sanity check.
- **Not a cross-config generalisation claim.**

### Held-out config (`held_out_config`)
- Train uses base config; test uses a different held-out config/realization (different seed and perturbed noise/synapse/stimulus parameters; same neuron count for feature-shape compatibility in current prototype).
- Purpose: stronger generalisation check.
- Must be reported as held-out config. Still synthetic.

## Baselines and models

Required baselines (implemented): random, majority, rate/feature centroid, supervised softmax.  
Additional model (implemented): reward-modulated online decoder (decoder-side).  
Optional future: temporal RNN/TCN/SNN models (not implemented yet).

## Metrics

- Accuracy
- Precision/recall/F1 (macro)
- Confusion matrix
- Prediction counts / support
- Train online reward accuracy (reward-modulated)
- Runtime (elapsed seconds)

## Reproducibility rules

- Set explicit seeds for simulator/config and decoder initialization.
- Save config + test config + evaluation mode + trial records.
- Store dataset manifests and SHA-256 integrity hashes.
- Do not overwrite imported datasets silently when content differs.
- Label all outputs as synthetic simulation results.

## Leakage checks (required)

- Automated tests assert observation contains no forbidden fields.
- Automated tests assert stimulus/label/seed values are not present in observation.
- Any new measurement/modality must be reviewed against forbidden-field policy.

## Current limitations

- Held-out config currently varies realization parameters but keeps network size fixed.
- No separate validation split workflow in UI (train/test handled by runner; dataset manager stores generated datasets).
- No cross-session deterministic replay UI button yet (seeds/configs are recorded).
- Small network sizes used in tests for speed.
