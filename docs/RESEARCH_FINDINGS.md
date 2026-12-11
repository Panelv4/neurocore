# RESEARCH_FINDINGS.md

## Neural Signal Catcher (NSC) 0.1.0 — Gate 1 Research Findings

**Date:** 2026-12-11  
**Author:** NSC engineering agent (research pass)  
**Status:** Gate 1 research complete for v0.1 scope; some items remain PARTIALLY_VERIFIED/UNVERIFIED where hardware or toolchains were unavailable.

This document records findings from official documentation and local tests. Every important claim cites a source from `SOURCE_REGISTER.md` (SR-xxx).

---

## A. BrainFlow

### A1. What BrainFlow is
- BrainFlow provides a board-agnostic data acquisition API (`BoardShim`), signal-processing API (`DataFilter`), and ML/downstream helpers (`MLModel`). Core is C/C++ with language bindings. (SR-003, SR-010, SR-023)
- **Verification:** VERIFIED_DOCUMENTATION.

### A2. Synthetic Board (critical for v0.1)
- Board: `BoardIds.SYNTHETIC_BOARD` (id `-1`). No real hardware required. "It can be extremely useful during development." (SR-001)
- Supported platforms listed by docs: Windows >= 8.1, Linux, macOS, devices like Raspberry Pi, Android, iOS. (SR-001)
- Local test (Linux x86_64, Python 3.11.2, brainflow 5.24.0): prepare/start/get_board_data/stop/release succeeded; 500 samples over ~2 s at 250 Hz; shape `(32, 500)`; monotonic UNIX timestamps. (SR-011)
- **Verification:** VERIFIED_DOCUMENTATION (cross-platform claim); VERIFIED_BY_TEST (Linux/Python path). Android/iOS/macOS/Windows synthetic execution NOT tested in this session.

### A3. Data format / metadata
- `get_board_data()` returns 2D `double` array `[num_channels x num_data_points]`. Rows = channels; columns = samples/packages. (SR-002)
- Board-agnostic metadata methods: `get_sampling_rate`, `get_eeg_channels`, `get_eeg_names`, `get_timestamp_channel`, `get_marker_channel`, `get_package_num_channel`, `get_num_rows`, `get_board_descr`, etc. (SR-002, SR-003)
- Synthetic board descriptor (docs and local): sampling_rate 250, 16 EEG channels (`Fz,C3,Cz,C4,Pz,PO7,Oz,PO8,F5,F7,F3,F1,F2,F4,F6,F8`), eeg rows 1-16, accel 17-19, gyro 20-22, timestamp 30, marker 31, package_num 0, num_rows 32. Units: EXG in uV where possible; timestamps UNIX (microsecond precision). (SR-002, SR-011)
- **Verification:** VERIFIED_DOCUMENTATION + VERIFIED_BY_TEST (synthetic board descriptor).

### A4. Acquisition lifecycle
- Lifecycle: construct `BoardShim(board_id, params)` -> `prepare_session()` -> `start_stream()` -> read via `get_board_data()` / `get_current_board_data(n)` -> `stop_stream()` -> `release_session()`. (SR-003)
- `insert_marker(value)` supports event markers; streamer/file outputs supported via `add_streamer`. (SR-003, SR-001 streaming/playback context)
- `BrainFlowInputParams` fields include serial_port, mac_address, ip_address, ip_port, ip_protocol, timeout, serial_number, file, master_board, etc. (SR-003)
- **Verification:** VERIFIED_DOCUMENTATION; lifecycle VERIFIED_BY_TEST on Synthetic Board.

### A5. Signal-processing APIs (DataFilter)
- Available operations (local inspection + docs): detrend (NONE/CONSTANT/LINEAR), bandpass/bandstop (Butterworth/Bessel/Chebyshev Type 1, zero-phase variants), environmental noise removal (50/60/50&60 Hz), wavelet denoise/transform, FFT/PSD/Welch, band power, window ops (Hanning/Hamming/Blackman Harris), downsample, CSP/ICA, etc. (SR-003, SR-011)
- `get_avg_band_powers` uses standard bands 2-4, 4-8, 8-13, 13-30, 30-45 Hz by default; delegates to `get_custom_band_powers`. Docs state preprocessing includes demean, 48-52/58-62 Hz notches when applicable (and not near Nyquist in problematic way), edge-guard trimming based on filter settling; minimum samples required. (SR-003)
- Local test: at 250 Hz, `get_band_power_info(250, True)` => `nfft=512, edge_samples=330, minimum_samples=1172, edge_seconds=1.32, frequency_resolution=0.48828125 Hz`. Calling `get_avg_band_powers` with 500 samples raised `INVALID_BUFFER_SIZE_ERROR` with the same minimum-sample explanation. (SR-011)
- **Verification:** VERIFIED_BY_TEST for tested functions; VERIFIED_DOCUMENTATION for broader API.

### A6. Android SDK / AAR / integration
- Official Android path is Java binding + native libs packaged as `brainflow-android.aar` (release asset) or manual jniLibs+jar. (SR-004, SR-005, SR-006, SR-008)
- BrainFlow 5.23.0 blog states Android support covers **all BLE devices and all TCP/IP devices already supported by BrainFlow**. **Serial-port devices are not supported on Android.** (SR-005)
- Prebuilt package: `minSdk = 31` or higher (native libs require Android 12+). ABIs: arm64-v8a, armeabi-v7a, x86, x86_64. (SR-005, SR-006)
- BLE permissions: `BLUETOOTH_SCAN` (optionally `neverForLocation`) and `BLUETOOTH_CONNECT`; runtime request required. (SR-005, SR-020)
- Build example uses AGP 9.4, Gradle 9.8, Java 17 bytecode, Android SDK Platform 37 / Build Tools 37.0.0, JDK 21 verified for Gradle wrapper. (SR-005, SR-006)
- **Verification:** VERIFIED_DOCUMENTATION. NOT build-verified in this sandbox (no JDK/Android SDK/Gradle). NOT device-verified.

### A7. Desktop SDK availability
- Python package on PyPI (`brainflow==5.24.0`) installs on Linux x86_64 and works (synthetic board verified). (SR-007, SR-011)
- Docs state precompiled support for Linux x64/arm64, Windows x64/arm64, macOS x64/arm64; Python/Java/C#/R/Julia/Matlab bindings available. (SR-004)
- **Verification:** VERIFIED_BY_TEST on Linux x86_64 Python; PARTIALLY_VERIFIED for Windows/macOS (documented, not tested here).

### A8. Error handling / limitations observed
- BrainFlow raises typed errors (e.g. `BrainFlowError` with `INVALID_BUFFER_SIZE_ERROR`) when preconditions are not met (bandpower sample count). (SR-011)
- Board-specific capabilities vary by board/preset; metadata must be queried via BoardShim methods, not hardcoded. (SR-002, SR-003, SR-021)
- Android serial devices unsupported. (SR-005)
- **Verification:** VERIFIED_BY_TEST / VERIFIED_DOCUMENTATION.

---

## B. Flutter

### B1. Platform support
- Flutter supports Android (ARM32/ARM64/x86_64), iOS (ARM64), desktop macOS (x86_64/ARM64), Windows (x86_64/ARM64), Linux (x86_64/ARM64), and web. Desktop support is stable on the stable channel. (SR-012, SR-013)
- **Verification:** VERIFIED_DOCUMENTATION.

### B2. Native integration mechanisms
- Platform channels (MethodChannel/EventChannel) pass messages between Flutter and Android/iOS/macOS/Windows/Linux host code. (SR-014)
- Dart FFI (`dart:ffi`) supports C interop on mobile/desktop; FFI plugin packages can bundle native code via build hooks. FFIgen/JNIgen generate bindings. (SR-015, SR-012)
- **Verification:** VERIFIED_DOCUMENTATION.

### B3. Desktop build constraints
- Flutter desktop apps must be built on the target OS (Windows build on Windows, macOS on macOS, Linux on Linux). (SR-013)
- Requires platform toolchains (Visual Studio for Windows, Xcode/CocoaPods for macOS, clang/cmake/ninja/GTK/pkg-config etc. for Linux). (SR-013)
- **Verification:** VERIFIED_DOCUMENTATION.

### B4. Feasibility in this sandbox
- Flutter/Dart SDK not installed in this sandbox; no Android SDK/JDK/Gradle. (SR-022)
- Flutter SDK download is not possible under this session's outbound allowlist (Flutter SDK hosted outside allowlist; pub.dev packages may also be outside allowlist). (SR-022, environment constraint)
- **Verification:** VERIFIED_BY_TEST (environment inspection). Flutter implementation is NOT feasible to build/verify in this sandbox.

### B5. Flutter + BrainFlow integration options (evidence)
- **Third-party `flutter_brainflow` (berndie):** uses dart:ffi, build hook downloads BrainFlow release libs. Status "early development, not on pub.dev yet". Linux x64 "supported"; Android "builds and packages; not yet verified on a device"; no Windows/macOS support stated. Not an official BrainFlow binding. (SR-009)
- **Official BrainFlow Android path:** Java AAR + Android Studio/Gradle. (SR-004, SR-005, SR-006)
- **Official BrainFlow desktop path:** Python/C++/Java/C#/etc. bindings with precompiled libs. (SR-004, SR-007)
- A Flutter app could theoretically use platform channels (Android Java/Kotlin <-> BrainFlow AAR; desktop C++/FFI sidecar), but this requires building/maintaining multiple native adapters and Flutter toolchains on each target OS. (SR-014, SR-015)
- **Verification:** PARTIALLY_VERIFIED. No end-to-end Flutter+BrainFlow prototype was built in this session.

---

## C. MNE-Python

### C1. Platform support
- MNE-Python 1.13 (stable docs) requires Python >= 3.11. Supported platforms for installers: Linux (Ubuntu 20.04+), macOS 10.15+ (Intel/Apple Silicon), Windows 10+. (SR-016)
- No Android/iOS support is documented. MNE depends on scientific Python stack (NumPy/SciPy/Matplotlib and others). (SR-016)
- **Verification:** VERIFIED_DOCUMENTATION. Conclusion: MNE-Python is suitable for desktop/server Python workflows; it is NOT a viable direct Android runtime dependency for NSC 0.1.

### C2. Data model / I/O capabilities
- MNE reads BrainVision (`.vhdr/.vmrk/.eeg`), EDF/EDF+, BDF, GDF, EEGLAB, EGI, Nihon Kohden, etc. (SR-017)
- `mne.export.export_raw` supports BrainVision (`.vhdr/.vmrk/.eeg`, pybv), EEGLAB (`.set`, eeglabio), EDF (`.edf`, edfio). Export may not preserve all info; projections must be applied explicitly; annotation timing constraints apply. (SR-018)
- **Verification:** VERIFIED_DOCUMENTATION.

### C3. Signal processing capabilities
- MNE provides filtering, epochs, evoked, PSD/spectrum, time-frequency, annotations, montage/channel metadata, etc. (SR-017, SR-018; general MNE scope). Not exhaustively enumerated here because NSC 0.1 does not depend on MNE at runtime.
- **Verification:** PARTIALLY_VERIFIED (scope known; not exercised in this session).

### C4. Role in NSC 0.1
- MNE is **not selected as a required runtime dependency** for NSC 0.1 because: (1) no Android support; (2) large scientific stack; (3) NSC 0.1 needs a lightweight, portable acquisition+processing foundation that can map to both Python desktop and Android/Java BrainFlow APIs. MNE remains a recommended desktop interoperability/analysis tool for future phases. (SR-016, SR-017, SR-018)
- **Verification:** engineering decision (documented in ARCHITECTURE_DECISIONS.md).

---

## D. EEG Data Interoperability

### D1. BIDS EEG
- BIDS EEG raw data MUST be stored in European data format (`.edf`, EDF+ permitted) or BrainVision Core Data Format (`.vhdr/.vmrk/.eeg` triplet). BIDS recommends EDF/BrainVision and discourages other accepted formats where possible. (SR-019)
- Required sidecar metadata (stable spec): `EEGReference`, `SamplingFrequency`, `PowerLineFrequency`, `SoftwareFilters` (plus task/device fields depending on file context). `channels.tsv` requires `name`, `type`, `units` and should list channels in data order. `electrodes.tsv` requires `coordsystem.json` when present. (SR-019)
- BIDS is a dataset structure standard, not just a file format. NSC 0.1 can be "BIDS-aware" (export metadata and channels/events in compatible shapes) but full BIDS dataset packaging is a stretch for 0.1 without over-claiming. (SR-019)
- **Verification:** VERIFIED_DOCUMENTATION.

### D2. EDF / EDF+ / BDF / BrainVision
- EDF/EDF+: widely interoperable 16-bit format; EDF+ supports annotations. (SR-017, SR-019)
- BDF: BioSemi 24-bit variant of EDF. (SR-017)
- BrainVision: `.vhdr` header + `.vmrk` markers + `.eeg` binary data. (SR-017, SR-019)
- MNE supports reading these; export support varies by format/version and dependency (pybv/edfio/eeglabio). (SR-017, SR-018)
- **Verification:** VERIFIED_DOCUMENTATION.

### D3. NSC 0.1 format choice
- **Primary internal persistence:** JSON metadata + CSV raw/processed/feature tables (simple, inspectable, offline, zero extra deps). Chosen for transparency and testability.
- **Interoperability exports (v0.1):** CSV (inspection), BrainFlow-compatible CSV layout metadata, and a BIDS-inspired metadata bundle (dataset_description.json + eeg.json + channels.tsv + events.tsv + README) for recorded sessions. This is "BIDS-inspired / BIDS-aware" rather than a claim of full BIDS validator compliance.
- **Not implemented in v0.1:** native EDF/BDF/BrainVision binary writing (would require extra dependencies and careful validation). Documented as next step.
- **Verification:** engineering decision grounded in SR-017/018/019.

---

## E. Android Technical Requirements

### E1. Bluetooth Classic vs BLE
- BrainFlow Android support (official blog): "all BLE devices and all TCP/IP devices already supported by BrainFlow" supported on Android; **serial-port devices not supported on Android**. Wireless devices using Bluetooth SPP are treated as serial-port devices in that context. (SR-005)
- Implication: Android NSC path is viable for BrainFlow BLE/TCP-IP boards; not viable for serial-only boards. (SR-005)
- **Verification:** VERIFIED_DOCUMENTATION.

### E2. Android 12+ permissions
- Android 12+ (API 31+): `BLUETOOTH_SCAN`, `BLUETOOTH_CONNECT`, `BLUETOOTH_ADVERTISE` runtime permissions. Legacy `BLUETOOTH`/`BLUETOOTH_ADMIN` should be `maxSdkVersion=30`. `ACCESS_FINE_LOCATION` only when deriving physical location from scan results; `neverForLocation` flag on `BLUETOOTH_SCAN` can avoid location permission when not deriving location (some beacons may be filtered). (SR-020)
- BrainFlow Android example declares BLE feature, `BLUETOOTH_SCAN` with `neverForLocation`, `BLUETOOTH_CONNECT`; requests at runtime. (SR-005, SR-006)
- **Verification:** VERIFIED_DOCUMENTATION.

### E3. Runtime permissions / lifecycle / disconnection
- Dangerous permissions require runtime request. BrainFlow example checks/request permissions before preparing BLE board. (SR-005, SR-020)
- BrainFlowAndroidTest emphasizes lifecycle-safe cleanup / release session. (SR-006)
- **Verification:** VERIFIED_DOCUMENTATION.

### E4. Native SDK integration / ABIs / storage
- BrainFlow AAR bundles Java API + native libs for arm64-v8a, armeabi-v7a, x86, x86_64. Min SDK 31 in prebuilt example. (SR-005, SR-006)
- Local storage is available via Android app sandbox; no network upload required by NSC. (design constraint)
- **Verification:** VERIFIED_DOCUMENTATION.

### E5. Sandbox feasibility
- This environment has no Android SDK/JDK/Gradle/ADB. (SR-022)
- Therefore Android project can be source-complete but not built/run here.
- **Verification:** VERIFIED_BY_TEST.

---

## F. Environment / Tooling Reality Check (this session)

| Item | Observed | Status |
|---|---|---|
| OS | Linux e2b.local x86_64 | VERIFIED_BY_TEST |
| Python | 3.11.2 | VERIFIED_BY_TEST |
| pip / venv | available | VERIFIED_BY_TEST |
| node/npm | present | VERIFIED_BY_TEST |
| Flutter/Dart | not found | VERIFIED_BY_TEST |
| Java/JDK/Gradle | not found | VERIFIED_BY_TEST |
| Android SDK/adb | not found | VERIFIED_BY_TEST |
| BrainFlow Python | 5.24.0 installed in .venv, synthetic board runs | VERIFIED_BY_TEST |
| numpy/scipy/pandas | installed in .venv | VERIFIED_BY_TEST |
| Outbound network allowlist | github.com, codeload.github.com, api.github.com, registry.npmjs.org, pypi.org, files.pythonhosted.org | VERIFIED_BY_TEST (environment instruction) |

---

## G. Key Conclusions (Gate 1)

1. **BrainFlow Synthetic Board is a verified v0.1 signal source on Linux/Python.** (SR-011)
2. **BrainFlow Android integration is documented and plausible via official AAR (API 31+, BLE/TCP-IP only), but not build-verifiable in this sandbox.** (SR-005, SR-006, SR-022)
3. **Flutter is cross-platform on paper, but not buildable/verifiable here and BrainFlow Flutter bindings are third-party/immature for full target coverage.** (SR-009, SR-012, SR-013, SR-022)
4. **MNE-Python is desktop-only for practical NSC purposes and unsuitable as direct Android dependency.** (SR-016)
5. **BIDS recommends EDF/BrainVision; full BIDS packaging is possible as a later step, but NSC 0.1 should be honest ("BIDS-aware metadata bundle") unless fully validated.** (SR-019)
6. **NSC 0.1 must clearly label synthetic data and must not claim thought/emotion/memory decoding.** (project directive; scientific constraint)

---

## H. Open / Unverified Items

- Android APK build and runtime on a real device: UNVERIFIED in this sandbox.
- Flutter+BrainFlow end-to-end on any platform: UNVERIFIED.
- MNE runtime use in NSC: UNVERIFIED (intentionally not used in 0.1).
- Windows/macOS desktop runtime of NSC Python app: PARTIALLY_VERIFIED (code is cross-platform Python; only Linux execution tested).
- Full BIDS validator compliance: UNVERIFIED.
- Real EEG hardware acquisition: OUT OF SCOPE / UNVERIFIED (no hardware; synthetic only).