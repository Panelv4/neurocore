# SOURCE_REGISTER.md

## Neural Signal Catcher (NSC) 0.1.0

**Date:** 2026-12-11  
**Scope:** Sources consulted for Gate 1 (Research) and Gate 2 (Architecture).  
**Rule:** Only sources actually consulted during this session are listed. No fabricated citations.

---

## SR-001 — BrainFlow Supported Boards (Synthetic/Playback/Streaming)
- **URL:** https://brainflow.readthedocs.io/en/stable/SupportedBoards.html
- **Type:** Official documentation (Read the Docs, stable)
- **Date accessed:** 2026-12-11
- **Version/context observed:** BrainFlow docs "stable" (site footer shows stable; PyPI package under test is 5.24.0; Android AAR release referenced by BrainFlow blog is 5.23.0)
- **Relevant platforms:** Cross-platform (per-page platform lists)
- **Key facts used:** Synthetic Board supported on Windows >= 8.1, Linux, macOS, devices like Raspberry Pi, Android, iOS. Board ID `BoardIds.SYNTHETIC_BOARD`. No hardware required. Playback/Streaming board platform lists. Galea supported platforms include Android; Cyton/Ganglion Native are serial/BLE-dongle dependent.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-002 — BrainFlow Data Format Description
- **URL:** https://brainflow.readthedocs.io/en/stable/DataFormatDesc.html
- **Type:** Official documentation (Read the Docs, stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** `get_board_data()` returns 2D array `[num_channels x num_data_points]`. Rows are channels (EEG/EMG/ECG/accel/timestamp/etc.), columns are packages. `get_eeg_channels()`, `get_sampling_rate()`, `get_timestamp_channel()`, `get_board_descr()` provide board-agnostic metadata. Synthetic board descriptor: 250 Hz, 16 EEG channels named `Fz,C3,Cz,C4,Pz,PO7,Oz,PO8,F5,F7,F3,F1,F2,F4,F6,F8`, 32 rows, timestamp channel 30, marker channel 31, package num channel 0. Timestamps are UNIX timestamps (microsecond precision; some boards generate on PC side). Units: EXG in uV where possible. Presets: DEFAULT/AUXILIARY/ANCILLARY.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-003 — BrainFlow User API
- **URL:** https://brainflow.readthedocs.io/en/stable/UserAPI.html
- **Type:** Official documentation (Read the Docs, stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** Three modules: BoardShim (acquisition), DataFilter (signal processing), MLModel (ML). `prepare_session()`, `start_stream(num_samples, streamer_params)`, `get_board_data()`, `get_current_board_data(n)`, `stop_stream()`, `release_session()`, `insert_marker()`. DataFilter: detrend, bandpass/bandstop/notch (`remove_environmental_noise`), wavelet denoise/transform, FFT/PSD (Welch), band power, downsample, windowing, etc. `get_avg_band_powers` uses 2-4,4-8,8-13,13-30,30-45 Hz bands and applies preprocessing (demean, 50/60 Hz notch when applicable, edge-guard trimming). `get_band_power_info` reports `nfft`, `edge_samples`, `minimum_samples`, `edge_seconds`, `frequency_resolution`. Minimum-sample constraint is real (error if too short). `BrainFlowInputParams` carries serial_port/mac_address/ip_address/ip_port/etc.
- **Verification status:** VERIFIED_DOCUMENTATION; minimum-sample behavior also VERIFIED_BY_TEST (see SR-011).

## SR-004 — BrainFlow Build/Install Instructions
- **URL:** https://brainflow.readthedocs.io/en/stable/BuildBrainFlow.html
- **Type:** Official documentation (Read the Docs, stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** Python binding: `python -m pip install brainflow` (PyPI, precompiled). Core C/C++ dynamic libs; bindings call into them. Android: prebuilt jniLibs + `brainflow-jar-with-dependencies.jar` from release; or build with Android NDK+CMake+Ninja for ABIs (arm64-v8a, armeabi-v7a, x86_64, x86). Android NDK 25.1.8937393, `-DANDROID_NATIVE_API_LEVEL=android-24` noted in build docs. Java binding requires compiled core module for non-prebuilt cases. Desktop C++ build via CMake. Linux compilation inside manylinux for distributable libs.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-005 — BrainFlow Android Blog/Tutorial (Official)
- **URL:** https://brainflow.org/2026-09-26-brainflow-android-tutorial/
- **Type:** Official BrainFlow project blog/tutorial
- **Date accessed:** 2026-12-11
- **Key facts used:** "BrainFlow on Android: From the To-Do List to a Working App" (2026-09-26). BrainFlow 5.23.0 Android support covers **all BLE devices and all TCP/IP devices already supported by BrainFlow**; **devices that require a serial port are not supported on Android**. Uses `brainflow-android.aar` from release. `minSdk = 31` (or higher) for prebuilt package; native libs require Android 12+. Bundled ABIs: arm64-v8a, armeabi-v7a, x86, x86_64. BLE permissions (Android 12+): `BLUETOOTH_SCAN` (optionally `neverForLocation`), `BLUETOOTH_CONNECT`; runtime request required. Example uses Java 17 bytecode, AGP 9.4/Gradle 9.8/JDK 21 verified, Android SDK Platform 37/Build Tools 37.0.0. Physical Android 12+ device with BLE required for real BLE test. TCP/IP devices need `INTERNET` (+ `ACCESS_NETWORK_STATE`; Android 17+ LAN case notes `ACCESS_LOCAL_NETWORK`).
- **Verification status:** VERIFIED_DOCUMENTATION (official project post). Not independently build-verified in this sandbox (no Android SDK/JDK).

## SR-006 — BrainFlowAndroidTest Repository (Official Example)
- **URL:** https://github.com/brainflow-dev/BrainFlowAndroidTest
- **Type:** Official BrainFlow GitHub repository (example)
- **Date accessed:** 2026-12-11
- **Key facts used:** Learning-focused Android example. Uses local `brainflow-android.aar` in `app/libs/`. Min Android 12 / API 31 (native libs use API 31). BrainFlow 5.23.0 AAR (tag 5.23.0, commit `7994b54b4ee23898456d96446dc7e51ebfa18840`), JNA 5.19.1. ABIs arm64-v8a, armeabi-v7a, x86, x86_64. Tested on Samsung Galaxy S23 Ultra / Android 15 with Muse S Athena (2026-09-26). Does not require CMake/Maven/Ninja/NDK to build the app when using bundled AAR. Gradle structure present (build.gradle, settings.gradle, gradle wrapper).
- **Verification status:** VERIFIED_DOCUMENTATION (repo README/structure inspected via GitHub API & web search). Not build-verified in this sandbox.

## SR-007 — BrainFlow PyPI Package
- **URL:** https://pypi.org/project/brainflow/
- **Type:** Package registry
- **Date accessed:** 2026-12-11
- **Key facts used:** `brainflow 5.24.0` available on PyPI (wheel `py3-none-any`). Python >= 3.5.6. Summary: "Python Binding for BrainFlow".
- **Verification status:** VERIFIED_BY_TEST (installed locally: `pip show brainflow` => Version 5.24.0; synthetic acquisition executed successfully).

## SR-008 — BrainFlow GitHub Releases (AAR availability)
- **URL:** https://api.github.com/repos/brainflow-dev/brainflow/releases?per_page=10
- **Type:** Official GitHub release metadata (API)
- **Date accessed:** 2026-12-11
- **Key facts used:** Release 5.23.0 contains `brainflow-android.aar` (and jar/nupkg/compiled_libs). Releases 5.22.2, 5.22.1 also contain `brainflow-android.aar`. 5.24.0 release assets not observed in the inspected releases page; PyPI has 5.24.0 Python package.
- **Verification status:** VERIFIED_DOCUMENTATION (API response observed).

## SR-009 — flutter-brainflow (Third-party Dart/Flutter binding)
- **URL:** https://github.com/berndie/flutter-brainflow
- **Type:** Third-party GitHub repository (NOT official BrainFlow binding)
- **Date accessed:** 2026-12-11
- **Key facts used:** "Dart/Flutter bindings for BrainFlow... Status: early development, not on pub.dev yet. Uses dart:ffi against BrainFlow's C API. The native libraries (BrainFlow 5.23.0) are bundled automatically by a build hook; there is no platform channel code." Platform table: "Linux x64 | supported", "Android (minSdk 31) | builds and packages; not yet verified on a device". Notes desktop Linux Bluetooth needs libdbus-1.so.3 / libbluetooth.so.3. No Windows/macOS support stated. Vendor SDK helpers not bundled.
- **Verification status:** VERIFIED_DOCUMENTATION (README inspected via web search). Not tested.

## SR-010 — BrainFlow Dev/Build Notes (DataHandler/BandPower changes context)
- **URL:** https://brainflow.readthedocs.io/en/stable/BrainFlowDev.html
- **Type:** Official documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Contribution/build/test guidance; code style; emulator; CI; core is C/C++.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-011 — Local BrainFlow synthetic acquisition & processing test
- **URL:** local execution (this sandbox)
- **Type:** Experimental verification (command-line test)
- **Date accessed:** 2026-12-11
- **Environment:** Linux e2b.local x86_64, Python 3.11.2, `brainflow==5.24.0` (PyPI), `numpy`, `scipy`, `pandas` installed in venv.
- **Key facts used:** `BoardShim(BoardIds.SYNTHETIC_BOARD)` prepared/started/stopped/released successfully. Data shape `(32, 500)` after ~2s at 250 Hz. `sampling_rate=250`, `timestamp_channel=30`, `marker_channel=31`, `eeg_channels=[1..16]`. Timestamps monotonic UNIX floats. DataFilter detrend/bandpass/notch/Welch PSD/band power functions executed. `get_avg_band_powers` raised `INVALID_BUFFER_SIZE_ERROR` for 500 samples at 250 Hz with message "Band powers need at least 1172 samples: 512 for Welch and 330 at each edge for filter settling; received 500." `get_band_power_info(250, True)` returned `{'nfft': 512, 'frequency_resolution': 0.48828125, 'edge_samples': 330, 'minimum_samples': 1172, 'edge_seconds': 1.32}`.
- **Verification status:** VERIFIED_BY_TEST

## SR-012 — Flutter FAQ / Platform support
- **URL:** https://docs.flutter.dev/resources/faq
- **Type:** Official Flutter documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Flutter supports mobile (Android ARM32/ARM64/x86_64, iOS ARM64), desktop (macOS x86_64/ARM64, Windows x86_64/ARM64, Linux x86_64/ARM64), web. Desktop support available on stable channel for macOS/Windows/Linux. Platform channels/FFI/jnigen/ffigen for native interop. "Can compile and deploy Flutter apps to iOS, Android, web, desktop (macOS, Windows, Linux), and embedded devices."
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-013 — Flutter Desktop Support
- **URL:** https://docs.flutter.dev/platform-integration/desktop
- **Type:** Official Flutter documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Desktop support for Windows/macOS/Linux; requires building on the targeted platform (Windows on Windows, macOS on macOS, Linux on Linux). Requires Flutter SDK + platform toolchains (Visual Studio/Xcode/clang+cmake+gtk+ninja+pkg-config etc.). `flutter create --platforms=windows,macos,linux .` adds desktop support.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-014 — Flutter Platform Channels
- **URL:** https://docs.flutter.dev/platform-integration/platform-channels
- **Type:** Official Flutter documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Platform channels pass messages between Flutter and Android/iOS/macOS/Windows/Linux. MethodChannel pattern; host-side implementations in Kotlin/Java/Swift/Objective-C/C++. Pigeon/FFIgen/JNIgen recommended for new projects but channels remain available.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-015 — Flutter Native Interop / Dart FFI
- **URL:** https://docs.flutter.dev/interop
- **URL (package dev):** https://docs.flutter.dev/packages-and-plugins/developing-packages
- **Type:** Official Flutter documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Dart FFI (`dart:ffi`) for C interop on desktop/mobile; FFIgen/JNIgen for bindings generation; FFI plugin packages (`--template=package_ffi`) bundle native code via build hooks.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-016 — MNE-Python Installation / Platform Support
- **URL:** https://mne.tools/stable/install/installers.html
- **URL:** https://mne.tools/stable/install/manual_install.html
- **URL:** https://mne.tools/stable/install/manual_install_python.html
- **Type:** Official MNE-Python documentation (stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** MNE-Python supported platforms: Linux (Ubuntu 20.04+), macOS 10.15+ (Intel/Apple Silicon), Windows 10+. Requires Python >= 3.11 for MNE 1.13. Conda/pip install. No Android support documented. MNE depends on scientific Python stack (numpy/scipy/matplotlib etc.).
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-017 — MNE-Python EEG I/O
- **URL:** https://mne.tools/stable/auto_tutorials/io/20_reading_eeg_data.html
- **Type:** Official MNE-Python tutorial (stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** Supports BrainVision (`read_raw_brainvision`, .vhdr/.vmrk/.eeg), EDF/EDF+ (`read_raw_edf`, 16-bit), BDF (`read_raw_bdf`, 24-bit BioSemi), GDF (`read_raw_gdf`), EEGLAB `.set` (via readers; also export), EGI, Nihon Kohden, etc. Export via `mne.export.export_raw` supports BrainVision, EDF (edfio), EEGLAB (.set) depending on version; export notes warn about metadata loss and unapplied projectors. XDF not natively supported out of the box (pyxdf/MNELAB).
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-018 — MNE-Python export_raw API
- **URL:** https://mne.tools/stable/generated/mne.export.export_raw.html
- **Type:** Official MNE-Python API reference (stable)
- **Date accessed:** 2026-12-11
- **Key facts used:** `export_raw(fname, raw, fmt='auto', *, physical_range='auto', add_ch_type=False, overwrite=False, verbose=None, ...)` supports BrainVision (.vhdr/.vmrk/.eeg via pybv), EEGLAB (.set via eeglabio), EDF (.edf via edfio). Warns: export may not preserve all info; projections not applied; `raw.info['meas_date']` must match `raw.annotations.orig_time` for annotations; first_time handled. EDF channel type/unit constraints apply.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-019 — BIDS EEG Specification
- **URL:** https://bids-specification.readthedocs.io/en/stable/modality-specific-files/electroencephalography.html
- **URL (v1.6.0 historical reference also consulted):** https://bids-specification.readthedocs.io/en/v1.6.0/04-modality-specific-files/03-electroencephalography.html
- **Type:** Official BIDS specification
- **Date accessed:** 2026-12-11
- **Key facts used:** EEG data MUST be stored in European data format (`.edf`, EDF+ permitted; `.EDF` capitalized not allowed) or BrainVision Core Data Format (`.vhdr/.vmrk/.eeg` triplet). EEGLAB `.set` and Biosemi `.bdf` listed as accepted in historical context but RECOMMENDED formats are EDF/BrainVision. Sidecar JSON required keys include `EEGReference`, `SamplingFrequency`, `PowerLineFrequency`, `SoftwareFilters` (REQUIRED in current stable table shown in search snippets; see exact version notes). `channels.tsv` required columns: `name`, `type`, `units` (order/name/type/units requirements per spec). `electrodes.tsv` requires `coordsystem.json`. BIDS emphasizes metadata sidecars and dataset structure.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-020 — Android Bluetooth Permissions
- **URL:** https://developer.android.com/develop/connectivity/bluetooth/bt-permissions
- **Type:** Official Android developer documentation
- **Date accessed:** 2026-12-11
- **Key facts used:** Android 12+ (API 31+): `BLUETOOTH_SCAN`, `BLUETOOTH_CONNECT`, `BLUETOOTH_ADVERTISE` are runtime permissions; legacy `BLUETOOTH`/`BLUETOOTH_ADMIN` should be limited with `maxSdkVersion=30`. `ACCESS_FINE_LOCATION` may be required if deriving physical location from scan results; can use `neverForLocation` on `BLUETOOTH_SCAN` and avoid location if not deriving location (with tradeoff: some beacons filtered). Android 11 and lower: `BLUETOOTH`, `BLUETOOTH_ADMIN`, `ACCESS_FINE_LOCATION` (runtime) for scan/discovery.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-021 — BrainFlow 5.22/5.23 release notes (Muse S Athena / Android context)
- **URL:** https://brainflow.org/2026-05-08-muse-anthena/
- **Type:** Official BrainFlow blog
- **Date accessed:** 2026-12-11
- **Key facts used:** Confirms recent BrainFlow API evolution (instance `get_board_sampling_rate`, presets behavior) and real-board preset complexity; reinforces need to query board metadata dynamically.
- **Verification status:** VERIFIED_DOCUMENTATION

## SR-022 — Local environment inspection
- **URL:** local execution (this sandbox)
- **Type:** Experimental verification
- **Date accessed:** 2026-12-11
- **Key facts used:** Linux x86_64 container (`Linux e2b.local ... x86_64`), Python 3.11.2, pip available, node/npm present. No Flutter/Dart/Java/JDK/Gradle/Android SDK/adb/cmake detected on PATH. No `/usr/lib/android-sdk`. `numpy/scipy/matplotlib` not preinstalled; installable via PyPI venv.
- **Verification status:** VERIFIED_BY_TEST

## SR-023 — BrainFlow README / general capabilities
- **URL:** https://github.com/brainflow-dev/brainflow (referenced indirectly through docs/PyPI)
- **Type:** Official project repository
- **Date accessed:** 2026-12-11 (metadata-level; detailed claims sourced from SR-001..SR-011)
- **Key facts used:** BrainFlow provides uniform data acquisition API, signal processing (DataFilter), ML module; C/C++ core with bindings.
- **Verification status:** PARTIALLY_VERIFIED (high-level; specific claims verified via SR-001..SR-011).
