# LIMITATIONS.md

## NSC 0.1.0 Known Limitations

**Date:** 2026-12-11

## 1. Cross-platform build/runtime verification

- **Android APK not built or run in this sandbox.** The environment does not have Android SDK/JDK/Gradle/ADB. The `android/` project is a source skeleton based on official BrainFlow Android documentation and is not build-verified here.
- **Windows and macOS desktop runtime not executed in this sandbox.** The Python desktop app is written to be portable (Python + BrainFlow + stdlib UI), but only Linux x86_64 was executed.
- **No GUI screenshots captured.** This sandbox session did not have a browser/screenshot tool available; no screenshots are fabricated.

## 2. Signal source / hardware

- **Synthetic data only.** v0.1 verifies BrainFlow Synthetic Board and an NSC simulated fallback. No real EEG device was connected or validated.
- **No human EEG acquisition workflow.** This is intentional for safety/ethics.
- **BrainFlow Android support is BLE/TCP-IP oriented; serial devices are not supported on Android** (per BrainFlow Android tutorial). Not tested here.

## 3. Data format / interoperability

- **No EDF/BDF/BrainVision binary export in v0.1.** NSC exports CSV/JSON and a BIDS-inspired metadata bundle. BIDS EEG raw data expects EDF or BrainVision; therefore the BIDS-inspired export is **not** BIDS-validated.
- **BIDS-inspired export is best-effort metadata mapping.** It should be reviewed before any external use.
- **CSV import assumes NSC-like numeric CSV structure** (header + numeric rows). It does not parse EDF/BrainVision/BDF.

## 4. Signal processing

- **BrainFlow band-power minimum window constraints apply.** For 250 Hz, BrainFlow `get_band_power_info` reports nfft=512, edge_samples=330, minimum_samples=1172 for filter-enabled avg band powers. NSC's windowed PSD integration is explicit but still limited by window length and spectral resolution.
- **Quality indicators are heuristics only.** They do not detect all artifacts (movement, EMG contamination, poor contact, eye blinks, etc.).
- **No advanced artifact rejection/ICA pipeline in v0.1.**

## 5. ML

- **ML demo uses synthetic labeled patterns only.** It does not represent real cognitive states.
- **No real-subject validation, no cross-subject evaluation, no clinical validation.**
- The model is a simple NumPy baseline for pipeline demonstration.

## 6. UI / packaging

- Desktop UI is a local web UI served by Python stdlib server; it is not a packaged native desktop binary.
- No installer/packager (PyInstaller/MSI/DMG) produced in this sandbox.
- No authentication/multi-user controls (local single-user research prototype).

## 7. Security / privacy

- Local-first by design, but no formal security audit.
- Users should not place sensitive personal identifiers in session metadata. The default participant field is a pseudonym.