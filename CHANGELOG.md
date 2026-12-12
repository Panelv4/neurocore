# Changelog

## Unreleased (NeuroCore prototype) - 2026-12-11

### Added
- NeuroCore synthetic research prototype (`neurocore/`) with strict simulator/observation/decoder separation.
- LIF/ALIF spiking simulator with linguistic stimulus encoding, configurable network dynamics, and trial variability.
- Observation gateway and measurement modality profiles (`intracellular_sim`, `extracellular_sim`, `lfp_like`) with forbidden-field leakage checks.
- Decoders: random, majority, rate/feature centroid, supervised softmax, reward-modulated online decoder.
- Experiment runner with `within_config` and `held_out_config` evaluation modes, metrics/confusion matrix, and JSON experiment records.
- Dataset/config store with SHA-256 integrity hashes, export/import, and tamper detection.
- Local stdlib API + static UI for simulation, visualization (actual simulation data), experiments, datasets, and history.
- NeuroCore docs in `docs/neurocore/` (research findings, source register, architecture, scientific requirements, modalities, protocol, data schema, risk register, validation plan, roadmap).
- Automated NeuroCore tests (`tests_neurocore/`).

### Notes
- Process deviation: a small prototype was implemented before NeuroCore docs were finalized; documented honestly in `docs/neurocore/`.
- Synthetic simulation only; no real EEG/human data; no mind-reading claims.

## 0.1.0 - 2026-12-11

### Added
- Gate 1 research documents (BrainFlow, Flutter, MNE, BIDS, Android Bluetooth, environment feasibility).
- Gate 2 architecture decision (Option D: Python scientific core + local web UI + Android source skeleton).
- Python NSC package (`nsc`) with:
  - BrainFlow Synthetic Board acquisition source (verified on Linux).
  - NSC simulated fallback synthetic source.
  - Ring buffer, start/stop/pause/resume, markers, timestamps.
  - Processing: detrend, band-pass, notch, baseline correction, segmentation, Welch PSD, band power, quality indicators.
  - Feature extraction: mean, variance, std, RMS, peak-to-peak, signal power, spectral entropy, band/relative band powers.
  - Local experiment store (manifest JSON, raw CSV, events, derived outputs).
  - CSV/JSON export bundle and BIDS-inspired metadata bundle (non-EDF).
  - Reproducible synthetic ML baseline demo with metrics/confusion matrix.
  - Offline local web UI (9 screens) and JSON API.
- Android source skeleton (`android/`) following BrainFlow Android AAR pattern (not build-verified in sandbox).
- Automated tests (26 tests passing in this environment).
- README, methodology, limitations, risk/compatibility docs.

### Known limitations
- Android APK not built/verified in this sandbox (no Android SDK/JDK/Gradle).
- No Windows/macOS runtime execution in this sandbox.
- No real EEG hardware validation.
- BIDS-inspired export is not full BIDS binary packaging.