# Changelog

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