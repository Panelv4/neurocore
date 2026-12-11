# TEST_REPORT.md

## NSC 0.1.0 Test Report

**Date:** 2026-12-11  
**Environment:** Linux e2b.local x86_64, Python 3.11.2, brainflow 5.24.0 (PyPI), numpy 2.4.6, pandas 3.0.4, scipy 1.17.1

## Automated tests (pytest)

Command:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -v
```

Result:

```text
============================= test session starts ==============================
platform linux -- Python 3.11.2, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/user/neurocore
configfile: pyproject.toml
testpaths: tests
collected 26 items

tests/test_acquisition.py ......                                         [ 23%]
tests/test_app_api.py .                                                  [ 26%]
tests/test_features.py ...                                               [ 38%]
tests/test_ml.py ...                                                     [ 50%]
tests/test_processing.py .........                                       [ 84%]
tests/test_storage.py ....                                               [100%]

============================== 26 passed in 4.85s ==============================
```

## What the tests cover

- **Acquisition/buffering:** ring buffer append/wraparound/shape validation; simulated source lifecycle, sampling/timestamps, pause/resume, marker insertion; BrainFlow Synthetic Board start/stop/data shape/timestamp monotonicity (when BrainFlow installed).
- **Processing:** detrend, band-pass, notch, baseline correction, segmentation, Welch PSD, band powers, quality heuristics.
- **Features:** mean/RMS/signal power/spectral entropy/band power ratios; multi-channel extraction; definitions present.
- **Storage:** session persistence/reload, raw CSV round-trip, events, integrity check, CSV import, CSV bundle export, BIDS-inspired bundle export.
- **ML:** synthetic dataset generation, stratified split disjointness, demo pipeline metrics/confusion matrix and leakage guard note.
- **App API:** health/status/start/latest/save/stop/list/export lifecycle using simulated source.

## Manual smoke test (local desktop app)

Command (server):

```bash
PYTHONPATH=. .venv/bin/python -m nsc --host 127.0.0.1 --port 8765 --data-root /tmp/nsc_smoke_data
```

Observed (2026-12-11, local HTTP API calls):
- `/api/health` returned `{"ok": true, "version": "0.1.0"}`.
- Started `synthetic_nsc` source (250 Hz, 8 EEG channels) successfully.
- `/api/acquisition/latest?n=200` returned 200 samples, 8 channels, timestamps.
- `/api/processing/run` returned steps `[detrend, notch, bandpass, psd_welch, bandpowers]`, `quality overall ok`, alpha band power computed.
- `/api/features/run` returned features for 8 channels; alpha relative power ~0.714 on simulated alpha-dominant signal.
- `/api/recording/save` saved session (`samples: 4300`).
- `/api/export/bundle` produced CSV and BIDS-inspired export folders.
- `/api/ml/run_demo` returned test accuracy 1.0, F1 1.0, majority baseline 0.5, confusion matrix `[[15,0],[0,15]]` (synthetic separable pattern demo).

## Not tested (blocked/unavailable)

- Android APK build: **NOT RUN** (no Android SDK/JDK/Gradle in sandbox).
- Android runtime/device: **NOT RUN**.
- Windows/macOS desktop runtime: **NOT RUN** (only Linux executed).
- Real EEG hardware: **NOT RUN** (out of scope; no hardware).
- GUI screenshots: **NOT CAPTURED** (no browser/screenshot tooling in headless sandbox). No fabricated screenshots.