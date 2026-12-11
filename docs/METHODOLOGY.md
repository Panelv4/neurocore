# METHODOLOGY.md

## NSC 0.1.0 Scientific Methodology (Research Prototype)

**Date:** 2026-12-11

## 1. Purpose

NSC 0.1.0 establishes a software foundation for handling EEG-like signal data in a reproducible, transparent way. The v0.1 workflow uses **synthetic signals only** (or user-imported CSV files). It is designed for engineering validation and research-process scaffolding, not for clinical or cognitive-state claims.

## 2. Data origin

NSC records `data_origin` / `source_type` for every session:

- `synthetic_brainflow`: BrainFlow Synthetic Board (software-generated).
- `synthetic_nsc`: NSC built-in deterministic sine+noise simulator (fallback).
- `imported_file`: imported CSV dataset.

No real human EEG is recorded by v0.1.

## 3. Acquisition protocol (synthetic)

1. Select source (BrainFlow Synthetic Board preferred).
2. Create session metadata (participant pseudonym, task description, notes).
3. Start acquisition. NSC stores a live ring buffer for visualization and drains samples into an in-memory raw recording buffer.
4. Optionally insert event markers.
5. Stop/pause/resume as needed.
6. Save session: write immutable raw CSV + manifest JSON + events JSON.

Raw data is preserved as recorded. Processing is performed on copies.

## 4. Signal processing protocol

Default processing (configurable in UI/API):
- Detrend: constant (mean removal) via BrainFlow DataFilter.
- Notch: 50/60 Hz environmental noise removal via BrainFlow DataFilter.
- Band-pass: Butterworth zero-phase band-pass via BrainFlow DataFilter.
- Baseline correction (optional): mean subtraction over a baseline window.
- PSD: Welch PSD via BrainFlow DataFilter.
- Band power: PSD-integrated power in delta/theta/alpha/beta/gamma bands.

All parameters are returned in the processing report and can be saved as derived outputs.

### Known signal-processing constraint
BrainFlow `get_avg_band_powers()` applies filter-settling edge guards and requires a minimum sample count (e.g. 1172 samples at 250 Hz, per BrainFlow `get_band_power_info` observed locally). NSC reports this constraint and uses explicit PSD integration for windowed analysis.

## 5. Feature extraction

Per-channel numerical features (no cognitive labels):
- Mean
- Variance (population)
- Standard deviation (population)
- RMS
- Peak-to-peak
- Signal power (mean square)
- Zero-crossing rate
- Spectral entropy (normalized Shannon entropy of PSD)
- Absolute/relative band powers (delta/theta/alpha/beta/gamma)

## 6. ML baseline (synthetic demonstration)

The v0.1 ML demo is a **sanity-check pipeline**, not a neuroscience claim.

- Dataset: synthetic two-class windows with different simulated alpha/beta amplitudes.
- Labels: `simulated_low_alpha` / `simulated_high_alpha` (explicitly NOT mental states).
- Split: stratified train/test split.
- Leakage control: standardization parameters fit on training set only.
- Model: small NumPy logistic regression baseline.
- Baseline comparison: majority-class baseline.
- Metrics: accuracy, precision, recall, F1, confusion matrix.
- Reproducibility: fixed random seed, recorded hyperparameters.

## 7. Data management / provenance

Each session directory contains:
- `manifest.json` (metadata, schema version, source, channels, sampling rate, processing history)
- `raw.csv` (immutable raw samples)
- `events.json` (markers)
- `processed/` (derived outputs)
- `features/` (feature outputs / ML reports)
- `exports/` (CSV/JSON or BIDS-inspired bundles)

Integrity checks verify manifest/raw presence, loadability, and timestamp monotonicity when available.

## 8. Export

- **CSV/JSON bundle:** NSC-native, preserves raw and metadata.
- **BIDS-inspired bundle:** includes BIDS-style metadata files (`dataset_description.json`, `participants.tsv`, `*_eeg.json`, `*_channels.tsv`, `*_events.tsv`) plus a CSV payload.
  - **Important:** BIDS EEG raw data expects EDF or BrainVision. NSC 0.1 does not write EDF/BrainVision binaries, so this export is not claimed as BIDS-validated.

## 9. Ethics and safety

- No human EEG recording in v0.1.
- No hidden recording.
- No automatic cloud upload.
- No diagnosis.
- No claims of mind reading.
- Future human EEG work requires appropriate equipment, qualified supervision, informed consent, and ethics approval.