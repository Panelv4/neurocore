# NeuroCore (Synthetic Research Prototype)

NeuroCore is a **local, synthetic-only** research prototype for exploring a strict black-box neural decoding workflow:

1. A hidden spiking simulator generates neural activity from linguistic stimuli.
2. An observation gateway exports only modality-allowed measurements.
3. Independent decoders predict the stimulus from observations only.
4. An experiment controller reveals ground truth after prediction for feedback/evaluation.

This is **not** a brain-reading product, not a clinical system, and not real EEG. All signals are simulated.

## What is implemented

- **Simulator** (`neurocore/simulator/`): LIF and adaptive LIF (ALIF) network, excitatory/inhibitory populations, synaptic delays/weights, noise, trial variability, deterministic seeds, linguistic stimulus encoder.
- **Measurement/gateway** (`neurocore/measurement/`, `neurocore/observation_gateway/`): measurement catalog, modality profiles (`intracellular_sim`, `extracellular_sim`, `lfp_like`), forbidden-field filtering.
- **Decoders** (`neurocore/decoder/`): random, majority, rate/feature centroid, supervised softmax, reward-modulated online decoder, small temporal decoders (TCN-lite / vanilla RNN, NumPy).
- **Experiments/evaluation** (`neurocore/experiments/`, `neurocore/evaluation/`): comparison runner, within-config and held-out-config evaluation modes, metrics/confusion matrix + bootstrap CIs, measurement ablations, shuffled-label negative control, robustness sweep, explicit train/val/blind-test split artifacts with sealed blind labels.
- **Storage** (`neurocore/storage/`): JSON dataset/config store with SHA-256 integrity hashes, export/import, tamper detection.
- **API/UI** (`neurocore/api/`, `neurocore/ui/`): local stdlib server + static UI (dashboard, simulator, visualizer, measurement monitor, experiment builder, dataset manager, validation/robustness, decoder/training, evaluation, history/replay, settings).

## Safety / honesty boundaries

- Synthetic simulation only. No human EEG, no invasive interfaces, no medical diagnosis.
- No mind-reading claims.
- Simulated LFP/EEG-like signals are proxies, not human recordings.
- Decoder observations do not include stimulus labels, seeds, weights, connectivity, or simulator internals.
- `within_config` evaluation is **not** cross-config generalisation. Use `held_out_config` for the stronger synthetic check.

## Run locally

```bash
cd /home/user/neurocore
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy
PYTHONPATH=. .venv/bin/python -m neurocore.api.server --host 127.0.0.1 --port 8787 --data-root ./neurocore_data
```

Or:

```bash
./scripts/run_neurocore.sh
```

Open http://127.0.0.1:8787.

## Tests

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -v
# Existing NSC tests (regression check):
PYTHONPATH=. .venv/bin/python -m pytest tests -q
```

## Docs

NeuroCore directive docs are in `docs/neurocore/` (see `docs/NEUROCORE_DOCUMENTATION_MAP.md`):

- `docs/neurocore/SOURCE_REGISTER.md`
- `docs/neurocore/RESEARCH_FINDINGS.md`
- `docs/neurocore/ARCHITECTURE_DECISIONS.md`
- `docs/neurocore/SCIENTIFIC_REQUIREMENTS.md`
- `docs/neurocore/MEASUREMENT_MODALITIES.md`
- `docs/neurocore/EXPERIMENT_PROTOCOL.md`
- `docs/neurocore/DATA_SCHEMA.md`
- `docs/neurocore/RISK_REGISTER.md`
- `docs/neurocore/VALIDATION_PLAN.md`
- `docs/neurocore/DEVELOPMENT_ROADMAP.md`

## Known limitations

- Custom NumPy LIF/ALIF prototype (not Brian2/NEST-backed yet).
- Small synthetic experiments; no real neural data.
- Reward-modulated learning is decoder-side (not biological synaptic STDP in simulator).
- No browser E2E screenshot automation in this environment.
- JSON storage is suitable for small prototype datasets only.
- Held-out config varies realization parameters but keeps network size fixed for feature-shape compatibility.
