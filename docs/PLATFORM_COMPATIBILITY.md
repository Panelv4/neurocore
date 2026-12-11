# PLATFORM_COMPATIBILITY.md

## Neural Signal Catcher (NSC) 0.1.0

**Date:** 2026-12-11

This matrix records what is supported by evidence, what was tested locally, and what remains unverified. It is intentionally conservative.

Legend:
- **VERIFIED_BY_TEST** — executed in this session/environment.
- **VERIFIED_DOCUMENTATION** — official docs state support; not executed here.
- **PARTIALLY_VERIFIED** — some evidence exists, but not end-to-end for NSC.
- **UNVERIFIED** — no direct verification.
- **UNSUPPORTED** — known not supported / not feasible in current scope.

---

## 1. Environment used for verification

| Item | Result | Status | Source |
|---|---|---|---|
| Sandbox OS | Linux e2b.local x86_64 | VERIFIED_BY_TEST | SR-022 |
| Python | 3.11.2 | VERIFIED_BY_TEST | SR-022 |
| BrainFlow Python | 5.24.0 installed via PyPI | VERIFIED_BY_TEST | SR-007, SR-011 |
| BrainFlow Synthetic Board acquisition | prepare/start/read/stop/release succeeded, 250 Hz, 32xN data | VERIFIED_BY_TEST | SR-011 |
| DataFilter (detrend/bandpass/notch/Welch/bandpower) | Core functions executed; bandpower min-sample constraint observed | VERIFIED_BY_TEST | SR-011 |
| Flutter SDK | Not installed | VERIFIED_BY_TEST | SR-022 |
| Android SDK / JDK / Gradle / adb | Not installed | VERIFIED_BY_TEST | SR-022 |
| Node/npm | Present (not used for NSC runtime) | VERIFIED_BY_TEST | SR-022 |

---

## 2. BrainFlow capability matrix

| Capability | Linux (Python) | Windows (Python) | macOS (Python) | Android (Java/AAR) | iOS | Notes / Source |
|---|---|---|---|---|---|---|
| Synthetic Board acquisition | VERIFIED_BY_TEST (5.24.0) | PARTIALLY_VERIFIED (docs say supported) | PARTIALLY_VERIFIED (docs say supported) | PARTIALLY_VERIFIED (docs say supported) | PARTIALLY_VERIFIED (docs say supported) | SR-001, SR-011 |
| BoardShim metadata (sampling/channels/timestamp) | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | SR-002, SR-011 |
| DataFilter basic DSP (detrend/bandpass/notch/Welch) | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | SR-003, SR-011 |
| Band power with quality/edge constraints | VERIFIED_BY_TEST (constraint observed) | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | SR-003, SR-011 |
| BLE board support | N/A (no BLE device tested) | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | VERIFIED_DOCUMENTATION (official Android tutorial states BLE supported) | PARTIALLY_VERIFIED | SR-005 |
| TCP/IP board support | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | VERIFIED_DOCUMENTATION | PARTIALLY_VERIFIED | SR-005 |
| Serial-port board support on Android | N/A | N/A | N/A | UNSUPPORTED (per BrainFlow Android tutorial) | N/A | SR-005 |
| BrainFlow AAR packaging | N/A | N/A | N/A | VERIFIED_DOCUMENTATION (5.23.0 release asset) | N/A | SR-005, SR-006, SR-008 |

---

## 3. NSC 0.1 application matrix

| NSC capability | Linux desktop (Python NSC app) | Windows desktop (Python NSC app) | macOS desktop (Python NSC app) | Android native (Kotlin/BrainFlow AAR project) | Status notes |
|---|---|---|---|---|---|
| Source code present | Yes | Yes | Yes | Yes (source skeleton) | VERIFIED_BY_TEST (repo inspection) |
| Offline synthetic acquisition (BrainFlow Synthetic Board) | VERIFIED_BY_TEST | PARTIALLY_VERIFIED (expected; not run) | PARTIALLY_VERIFIED (expected; not run) | UNVERIFIED (source-complete, not built) | SR-011, SR-022 |
| Offline synthetic acquisition (built-in fallback generator) | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | NSC tests / local run |
| Live waveform visualization | VERIFIED_BY_TEST (local web UI served on Linux) | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | Python stdlib server + browser UI |
| Signal processing pipeline (filter/notch/baseline/PSD/features) | VERIFIED_BY_TEST (unit tests) | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | NSC tests |
| Experiment persistence / reopen | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | NSC tests |
| CSV/JSON export | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | NSC tests |
| BIDS-inspired metadata bundle export | VERIFIED_BY_TEST (file generation) | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | Not BIDS-validator certified |
| ML baseline pipeline (synthetic labels) | VERIFIED_BY_TEST | PARTIALLY_VERIFIED | PARTIALLY_VERIFIED | UNVERIFIED | NSC tests |
| Build/run in this sandbox | VERIFIED_BY_TEST | UNVERIFIED (no Windows runner) | UNVERIFIED (no macOS runner) | UNSUPPORTED_IN_SANDBOX (no Android toolchain) | SR-022 |

---

## 4. Flutter feasibility (considered, not selected for v0.1 primary implementation)

| Question | Finding | Status | Source |
|---|---|---|---|
| Can Flutter target Android/Windows/Linux/macOS? | Yes (official). | VERIFIED_DOCUMENTATION | SR-012, SR-013 |
| Can Flutter call native code? | Yes (platform channels, dart:ffi, FFIgen/JNIgen). | VERIFIED_DOCUMENTATION | SR-014, SR-015 |
| Is Flutter toolchain available in this sandbox? | No. | VERIFIED_BY_TEST | SR-022 |
| Is there an official BrainFlow Flutter binding? | No official binding identified; third-party `flutter_brainflow` exists. | VERIFIED_DOCUMENTATION | SR-009 |
| Does `flutter_brainflow` cover all NSC targets? | README states Linux x64 supported; Android "builds and packages; not yet verified on a device"; no Windows/macOS support stated. | VERIFIED_DOCUMENTATION | SR-009 |
| Can NSC 0.1 be delivered as a verified Flutter+BrainFlow app in this session? | No. | VERIFIED_BY_TEST | SR-009, SR-022 |

---

## 5. MNE-Python feasibility

| Question | Finding | Status | Source |
|---|---|---|---|
| Runs on desktop Python? | Yes (Linux/macOS/Windows). | VERIFIED_DOCUMENTATION | SR-016 |
| Runs directly on Android? | No documented Android support; heavy scientific stack. | VERIFIED_DOCUMENTATION | SR-016 |
| Useful for EEG format interop (BrainVision/EDF/EEGLAB)? | Yes. | VERIFIED_DOCUMENTATION | SR-017, SR-018 |
| Used as NSC 0.1 runtime dependency? | No (not required; would break Android portability and add heavy deps). | Engineering decision | SR-016, SR-017, SR-018 |

---

## 6. Android-specific compatibility notes

| Item | Finding | Status | Source |
|---|---|---|---|
| Min API for BrainFlow prebuilt AAR | minSdk 31 (Android 12) required by prebuilt native libs in official example. | VERIFIED_DOCUMENTATION | SR-005, SR-006 |
| BLE runtime permissions (Android 12+) | `BLUETOOTH_SCAN` and `BLUETOOTH_CONNECT` required; `neverForLocation` if not deriving location. | VERIFIED_DOCUMENTATION | SR-005, SR-020 |
| Location permission | Not needed when not deriving location and `neverForLocation` is used (with scan-filter tradeoff); older Android compatibility differs. | VERIFIED_DOCUMENTATION | SR-020 |
| Serial devices | Not supported by BrainFlow on Android. | VERIFIED_DOCUMENTATION | SR-005 |
| Android build in this sandbox | Not possible (missing SDK/JDK/Gradle). | VERIFIED_BY_TEST | SR-022 |

---

## 7. Bottom line

- **Desktop (Linux) NSC 0.1:** VERIFIED_BY_TEST for synthetic acquisition, processing, storage, export, ML baseline, and local UI.
- **Desktop (Windows/macOS) NSC 0.1:** PARTIALLY_VERIFIED (portable Python code + documented platform support of dependencies; not run in this session).
- **Android NSC 0.1:** SOURCE-COMPLETE but BUILD/RUN UNVERIFIED in this sandbox. Official BrainFlow Android path is documented and used as the basis for the Android project skeleton.
- **Flutter single-codebase delivery:** NOT VERIFIED / NOT SELECTED for v0.1 primary delivery due to toolchain absence and BrainFlow-Flutter maturity/coverage gaps.