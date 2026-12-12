# Neural Signal Catcher (NSC)

**Version:** 0.1.0  
**Status:** Research prototype (software-only, synthetic data)  
**Primary targets:** Desktop (Linux/Windows/macOS via Python) + Android (source skeleton, BrainFlow AAR path)

Neural Signal Catcher (NSC) is an offline-first research prototype for EEG-style signal acquisition, visualization, processing, feature extraction, experiment management, and export.  
NSC 0.1.0 focuses on a **verified synthetic workflow**. It does **not** claim to decode thoughts, emotions, or memories, and it is **not** a medical device.

> **NeuroCore (new prototype, same repo):** this repository also contains the NeuroCore synthetic black-box neural-simulation + AI-decoder prototype (`neurocore/`, `tests_neurocore/`, `docs/neurocore/`). See [`README_NEUROCORE.md`](README_NEUROCORE.md). It is separate from the NSC 0.1.0 release.

> **Safety/scope notice**  
> - Synthetic/imported data only in v0.1. No unsupervised human EEG recording.  
> - No medical diagnosis.  
> - No hidden recording.  
> - Local-first storage (no automatic upload).

---

## What is verified in this environment

Verified on **Linux x86_64 / Python 3.11.2** in this sandbox (2026-12-11):

- BrainFlow `5.24.0` installed from PyPI.
- BrainFlow Synthetic Board acquisition works (`prepare/start/get_board_data/stop/release`).
- NSC desktop app runs locally (`python -m nsc`) and serves a web UI.
- API smoke test passed (start acquisition, live samples, processing, features, save, export, ML demo).
- Automated tests: `26 passed` (`PYTHONPATH=. .venv/bin/python -m pytest -q`).

Not verified in this sandbox:
- Android APK build/runtime (no Android SDK/JDK/Gradle in this environment).
- Windows/macOS desktop runtime (code is portable Python; not executed here).
- Real EEG hardware.

See `docs/PLATFORM_COMPATIBILITY.md` and `docs/RISK_REGISTER.md`.

---

## Repository layout

```text
.
├── README.md
├── CHANGELOG.md
├── pyproject.toml
├── .gitignore
├── docs/                       # Gate 1/2 research + methodology/limitations
│   ├── RESEARCH_FINDINGS.md
│   ├── SOURCE_REGISTER.md
│   ├── ARCHITECTURE_DECISIONS.md
│   ├── PLATFORM_COMPATIBILITY.md
│   ├── SCIENTIFIC_REQUIREMENTS.md
│   ├── RISK_REGISTER.md
│   ├── METHODOLOGY.md
│   └── LIMITATIONS.md
├── nsc/                        # Python package (verified desktop reference)
│   ├── acquisition/            # Source abstraction + BrainFlow + fallback synthetic
│   ├── processing/             # Filters, PSD/bandpower, quality indicators
│   ├── features/               # Numerical feature extraction
│   ├── experiments/            # Session manifest + local store
│   ├── storage/                # CSV/JSON + BIDS-inspired export
│   ├── ml/                     # Reproducible synthetic baseline demo
│   └── ui/                     # Offline local web UI
├── tests/                      # Automated tests (pytest)
├── android/                    # Android source skeleton (NOT build-verified here)
└── scripts/
    └── run_desktop.sh
```

---

## Desktop quick start (verified path: Linux/Python)

### 1. Create venv and install

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

### 2. Run tests

```bash
PYTHONPATH=. python -m pytest -q
```

### 3. Run the desktop app (local web UI)

```bash
python -m nsc --host 127.0.0.1 --port 8765 --data-root ./nsc_data
```

Then open: `http://127.0.0.1:8765`

The app is local-first and offline. It stores sessions under `--data-root`.

### CLI options

```bash
python -m nsc --help
```

- `--host` (default `127.0.0.1`)
- `--port` (default `8765`)
- `--data-root` (default `./nsc_data`)

---

## Desktop features (v0.1)

- **Signal acquisition abstraction**
  - BrainFlow Synthetic Board source (preferred, verified on Linux).
  - NSC simulated fallback source (labeled `synthetic_nsc`).
  - Start/stop/pause/resume (pause/resume supported by NSC sources).
  - Timestamps, ring buffer, in-memory raw recording, markers.
- **Live visualization**
  - Multi-channel waveform monitor (canvas), channel selection, window/refresh controls.
  - Sampling rate/source/state display.
- **Signal processing** (copy-based; raw preserved)
  - Detrend (constant).
  - Band-pass filter (BrainFlow Butterworth zero-phase).
  - Notch (50/60 Hz via BrainFlow).
  - Baseline correction (mean subtraction over baseline window).
  - Welch PSD.
  - Band powers (delta/theta/alpha/beta/gamma).
  - Simple quality indicators (flatline/clipping heuristics).
- **Feature extraction**
  - Mean, variance, std, RMS, peak-to-peak, signal power, zero-crossing rate.
  - Spectral entropy, band powers, relative band powers.
- **Experiment manager**
  - Session manifest (JSON), raw CSV, events, processing/feature outputs.
  - Session list/reopen/details.
  - Integrity checks.
- **Dataset/import/export**
  - CSV import as NSC session.
  - CSV/JSON export bundle.
  - BIDS-inspired metadata bundle (not EDF/BIDS-validated; see limitations).
- **ML foundation**
  - Reproducible synthetic labeled-pattern demo (not cognitive-state decoding).
  - Train/test split, scaler fit on train only, baseline classifier, metrics, confusion matrix.

---

## Android (source skeleton)

The Android project is in `android/`. It is **source-complete but not build-verified in this sandbox**.

- Uses the official BrainFlow Android integration pattern (`brainflow-android.aar` + Java API).
- Min SDK 31 (aligned with BrainFlow prebuilt AAR requirement).
- Declares Android 12+ BLE permissions for future BLE board use.
- Includes a Synthetic Board acquisition screen.

See [`android/README.md`](android/README.md) for build steps and prerequisites.

**APK:** not built in this environment (no Android SDK/JDK/Gradle). No APK is fabricated.

---

## Scientific/data-integrity rules

- Raw data is never overwritten by preprocessing.
- Timestamps, sampling rate, channel config, and source type are recorded.
- Synthetic data is explicitly labeled (`synthetic_brainflow` / `synthetic_nsc`).
- Processing parameters and history are recorded.
- ML demo uses synthetic labels and reports metrics honestly.

See `docs/SCIENTIFIC_REQUIREMENTS.md` and `docs/METHODOLOGY.md`.

---

## Known limitations (summary)

- Android not built/run in this sandbox.
- No real EEG hardware integration tested.
- BIDS-inspired export is metadata-only (no EDF/BrainVision binary export in v0.1).
- BrainFlow `get_avg_band_powers` has minimum-window constraints (edge settling); NSC reports/handles this.
- Desktop GUI screenshots not captured in this headless sandbox (no browser/tooling). No fabricated screenshots.

Full details: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

---

## Development gates status

| Gate | Status | Notes |
|---|---|---|
| 1. Research | Complete | `docs/RESEARCH_FINDINGS.md` + `SOURCE_REGISTER.md` |
| 2. Architecture | Complete | `docs/ARCHITECTURE_DECISIONS.md` |
| 3. Feasibility prototypes | Partial | Linux/Python BrainFlow Synthetic verified; Android build not verified in sandbox |
| 4. Core implementation | Complete (desktop reference) | Acquisition abstraction + UI + local app |
| 5. Scientific processing | Complete (v0.1 scope) | Filters/PSD/bandpower/quality/features with tests |
| 6. Data management | Complete | Sessions, persistence, import/export |
| 7. Initial AI foundation | Complete (synthetic demo) | Reproducible baseline pipeline |
| 8. Cross-platform verification | Partial | Linux verified; Windows/macOS/Android not executed here |
| 9. Release | Partial | Source/docs/tests ready; APK/screenshots not producible in sandbox |

---

## License

MIT (see `LICENSE`).
