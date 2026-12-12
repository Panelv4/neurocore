# NeuroCore Development Roadmap

Date: 2026-12-11

## Phase 0 — Project reframe and research (required first) 
Status: **PARTIALLY COMPLETED (deviation documented)**
- [x] Identified existing NSC code/docs naming conflict.
- [x] Produced NeuroCore source register and research findings (targeted, not exhaustive).
- [x] Documented architecture/scientific/measurement/protocol/data/risks/validation docs in `docs/neurocore/`.
- [ ] Full literature review and Brian2/NEST hands-on benchmark.

## Phase 1 — System definition and architecture
Status: **PARTIALLY COMPLETED**
- [x] Module boundaries: simulator, measurement, observation gateway, decoder, experiments/evaluation, storage, API/UI.
- [x] Forbidden-field observation contract.
- [x] Within-config vs held-out-config evaluation mode.
- [ ] Formal interface schemas versioned as standalone JSON schema files.

## Phase 2 — Neural simulator MVP
Status: **COMPLETED (prototype)**
- [x] LIF and adaptive LIF (ALIF) models.
- [x] Configurable network size/dt/duration/noise/seeds.
- [x] Excitatory/inhibitory populations, synaptic delays/weights, refractory periods.
- [x] Linguistic input encoder (character/word/sequence -> stimulus drive).
- [x] Trial-to-trial variability with deterministic seed support.
- [ ] Richer synapse models/plasticity inside simulator.

## Phase 3 — Measurement and observation layer
Status: **COMPLETED (prototype)**
- [x] Measurement catalog and modality profiles.
- [x] Observation recorder/exporter.
- [x] Black-box gateway filtering.
- [x] LFP-like synthetic proxy (labeled).
- [ ] More modalities/transforms (spike trains binned by custom windows, spectral features) with schema versioning.

## Phase 4 — Visualization and experiment control UI
Status: **PARTIALLY COMPLETED**
- [x] Dashboard, simulator controls, activity visualizer, measurement monitor, experiment builder, dataset manager, decoder/training view, evaluation dashboard, history, settings.
- [x] Real API-backed controls.
- [x] Visualization uses actual simulation data (raster/membrane/population/LFP proxy/sampled edges).
- [ ] Browser E2E/screenshot evidence.
- [ ] Rich replay controls over saved trial timelines.

## Phase 5 — Baseline AI decoder
Status: **COMPLETED (prototype)**
- [x] Random, majority, rate/feature centroid, supervised softmax baselines.
- [x] Train/eval pipeline and confusion metrics.

## Phase 6 — Advanced AI decoder
Status: **PARTIALLY COMPLETED**
- [x] Reward-modulated online decoder with feedback loop.
- [x] Small temporal decoders added (NumPy TCN-lite and vanilla RNN) behind existing decoder interface.
- [x] Temporal decoder included in comparison runner (small synthetic comparison; not a superiority claim).
- [ ] Confidence calibration and richer temporal feature models.

## Phase 7 — Dataset and benchmarking system
Status: **PARTIALLY COMPLETED**
- [x] Dataset generation from simulator+gateway.
- [x] SHA-256 integrity hashes, manifest, export/import.
- [x] Experiment records saved with configs/mode/trial records.
- [x] Explicit train/validation/blind-test split artifacts (`neurocore/experiments/splits.py`) with opaque IDs and sealed blind-label file.
- [ ] Full dataset browser UI workflow for split-based training/evaluation submission.

## Phase 8 — Evaluation, robustness, and scientific validation
Status: **PARTIALLY COMPLETED (milestone added)**
- [x] Baseline comparison metrics/confusion matrix.
- [x] Held-out config mode.
- [x] Automated tests for leakage/storage/reproducibility/API smoke.
- [x] Measurement ablation study (spike timing, spike counts/rates, membrane voltage, waveform proxy, population, combined).
- [x] Negative control (shuffled training labels).
- [x] Robustness sweep across seeds/noise levels/held-out configs (small-scale synthetic).
- [x] Bootstrap confidence intervals in reports (approximate, small-n).
- [x] Replay examples saved in experiment reports and UI replay panel.
- [ ] Larger ablations/noise robustness sweeps with more repeats/seeds.
- [ ] Failure-case report / error analysis.
- [ ] Statistical significance testing beyond bootstrap CIs.

## Phase 9 — Packaging and documentation
Status: **PARTIALLY COMPLETED**
- [x] Run script (`scripts/run_neurocore.sh`).
- [x] NeuroCore docs.
- [x] NeuroCore README (`README_NEUROCORE.md`).
- [ ] Final acceptance checklist with command evidence.
