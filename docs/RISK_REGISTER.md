# RISK_REGISTER.md

## Neural Signal Catcher (NSC) 0.1.0

**Date:** 2026-12-11

Risks are rated by Impact (H/M/L) and Likelihood (H/M/L). Status reflects Gate 1-2 assessment.

| ID | Risk | Impact | Likelihood | Status | Mitigation / Evidence |
|---|---|---|---|---|---|
| R-001 | Android build cannot be verified in this sandbox (no Android SDK/JDK/Gradle). | H | H (certain in this env) | OPEN | Provide source-complete Android project based on official BrainFlow Android example; document exact build prerequisites; do not fabricate APK/build results. (SR-005, SR-006, SR-022) |
| R-002 | Flutter+BrainFlow single codebase appears attractive but is not verifiable here and third-party binding coverage is incomplete. | H | H | MITIGATED | Do not select Flutter as primary 0.1 delivery. Use Python desktop core + Android native skeleton. Document decision. (SR-009, SR-012, SR-022) |
| R-003 | BrainFlow Android prebuilt AAR requires minSdk 31 / Android 12+. | M | H | ACCEPTED | Document clearly in Android project and compatibility matrix. (SR-005, SR-006) |
| R-004 | BrainFlow Android supports BLE/TCP-IP only, not serial boards. | M | M | ACCEPTED | Document limitation; NSC 0.1 uses synthetic source only. (SR-005) |
| R-005 | Band-power APIs require minimum sample windows (edge settling + nfft). Naive short-window calls fail. | M | H | MITIGATED | Verified constraint locally (1172 samples @250 Hz). NSC uses `get_band_power_info` / guards and reports insufficient-data state. (SR-003, SR-011) |
| R-006 | Over-claiming neuroscience meaning from synthetic/demo data. | H | M | MITIGATED | Hard claims-boundary doc; UI labels "synthetic"; no thought/emotion/memory decoding; ML labels are synthetic. (Directive, SCIENTIFIC_REQUIREMENTS.md) |
| R-007 | MNE cannot run on Android; adding it as core dep would block portability. | M | H | MITIGATED | Keep MNE out of runtime core; use BrainFlow DataFilter + NumPy for 0.1. (SR-016) |
| R-008 | EDF/Binary EEG export is easy to get subtly wrong (scaling/units/annotations). | M | M | MITIGATED | Do not claim native EDF/BDF binary export in 0.1. Export CSV + JSON + BIDS-inspired metadata bundle; document limitation. (SR-017, SR-018, SR-019) |
| R-009 | Raw data could be overwritten by preprocessing/export bugs. | H | M | MITIGATED | Immutable raw storage; derived outputs written separately; tests for integrity. |
| R-010 | UI rendering blocks acquisition. | M | M | MITIGATED | Acquisition runs in background thread; UI polls/downsamples buffered snapshots. |
| R-011 | Windows/macOS desktop not executed in this sandbox. | M | M | OPEN | Python+stdlib UI chosen for portability; document as PARTIALLY_VERIFIED. (SR-022) |
| R-012 | Third-party package/version drift (BrainFlow PyPI 5.24.0 vs GitHub AAR 5.23.0 observed). | L | M | OPEN | Pin/record versions in docs and metadata; Android project references 5.23.0 AAR per official release. (SR-007, SR-008) |
| R-013 | User expects a fully built Android APK in this environment. | M | H | OPEN | Be explicit: APK not built here because toolchain absent; provide build instructions and source-complete project. (SR-022) |
| R-014 | Local web UI depends on browser availability for desktop UX. | L | M | ACCEPTED | Browser is standard on target desktops; app is local/offline and also serves JSON API. |
| R-015 | Synthetic BrainFlow signal characteristics may be mistaken for real EEG. | H | M | MITIGATED | Prominent "SYNTHETIC" labels in UI, metadata, exports, and docs. |
| R-016 | Data leakage in ML demo (scaling/splitting mistakes). | M | M | MITIGATED | Split before fit/scaling; use pipeline; test for split isolation. |
| R-017 | Large generated files accidentally committed. | L | M | MITIGATED | `.gitignore` for venv, caches, local data, build outputs; keep sample data small. |