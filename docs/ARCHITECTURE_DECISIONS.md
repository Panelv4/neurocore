# ARCHITECTURE_DECISIONS.md

## Neural Signal Catcher (NSC) 0.1.0

**Date:** 2026-12-11  
**Gate:** 2 (Architecture)  
**Decision status:** Accepted for v0.1

---

## AD-001 — Architecture selection

### Context
NSC 0.1 must provide an offline-capable synthetic EEG acquisition workflow, live visualization, processing, experiment/data management, and an initial ML foundation. The directive requires Android and desktop support and asks to evaluate Flutter/native/shared options.

Hard evidence from Gate 1:
- BrainFlow Python 5.24.0 Synthetic Board works on Linux/Python in this sandbox (VERIFIED_BY_TEST). (SR-011)
- BrainFlow has an official Android path via `brainflow-android.aar` (Java), minSdk 31, BLE/TCP-IP support only, no serial on Android. (SR-005, SR-006, SR-008)
- Flutter is documented for Android/Windows/Linux/macOS, but Flutter SDK is not available in this sandbox and cannot be installed under allowlist constraints. (SR-012, SR-013, SR-022)
- Third-party `flutter_brainflow` exists but is early development, not on pub.dev, Linux x64 supported, Android "builds and packages; not yet verified on a device", no Windows/macOS support stated. (SR-009)
- MNE-Python is desktop Python-only for practical purposes; not suitable for Android runtime. (SR-016)
- This sandbox cannot build Android APKs (no JDK/Android SDK/Gradle). (SR-022)

### Options evaluated

#### Option A — Flutter with native BrainFlow integration (single Flutter app)
**Idea:** One Flutter UI calling BrainFlow via dart:ffi / native plugin.
- **Pros:** Single UI codebase; Flutter targets Android/desktop.
- **Cons:** No official BrainFlow Flutter binding. `flutter_brainflow` is third-party/early, Android not device-verified, Windows/macOS not stated. Flutter toolchain absent in sandbox. Would require desktop+Android native packaging/debugging per platform. High integration risk.
- **Evidence:** SR-009, SR-012, SR-013, SR-015, SR-022.
- **Verdict:** REJECTED for v0.1 primary delivery.

#### Option B — Flutter with platform-specific acquisition adapters
**Idea:** Flutter UI + Android platform channel to BrainFlow Java AAR + desktop adapter (FFI/process).
- **Pros:** Uses official BrainFlow Android AAR on Android; single UI.
- **Cons:** Still needs Flutter toolchain on every target OS; needs two native adapter implementations; cannot be built/verified here; increases complexity before scientific core exists.
- **Evidence:** SR-004, SR-005, SR-014, SR-015, SR-022.
- **Verdict:** REJECTED for v0.1 primary delivery (deferred).

#### Option C — Native Android and desktop implementations sharing a common scientific data model
**Idea:** Kotlin/Android app (BrainFlow AAR) + desktop app, sharing JSON/CSV schema and semantics.
- **Pros:** Uses official BrainFlow paths per platform. Clear separation. Android can be source-complete.
- **Cons:** Two UI codebases; desktop tech must be chosen; Android still not buildable here.
- **Evidence:** SR-004, SR-005, SR-006, SR-016.
- **Verdict:** PARTIALLY ACCEPTED (data model/shared schema principle).

#### Option D — Python scientific core + local web desktop app + Android native project skeleton (selected)
**Idea:** Implement the scientific core in Python (BrainFlow + NumPy/Pandas/stdlib), expose it through a local offline web UI (stdlib `http.server` + static HTML/CSS/JS). This delivers a working, testable desktop application on Linux/Windows/macOS where Python is available. Provide a separate Android-native project (Kotlin + BrainFlow AAR) structured per official example, sharing the same data model/export schema and UI concepts, but marked build-unverified in this sandbox.
- **Pros:** Fully verifiable now (Linux). Uses official BrainFlow Python SDK. No Flutter/Android toolchain required for core verification. Local web UI is responsive (desktop/mobile screen sizes) and offline. Scientific core is testable with pytest. Android project uses official AAR integration pattern.
- **Cons:** Not a single Flutter codebase. Desktop app is Python-runtime-based, not a compiled native binary. Android app is source-complete but not built in this sandbox. Two implementation stacks.
- **Evidence:** SR-001, SR-002, SR-003, SR-004, SR-005, SR-006, SR-007, SR-011, SR-022.
- **Verdict:** ACCEPTED for v0.1.

### Decision
Adopt **Option D**.

Rationale: NSC 0.1's primary risk is scientific/software correctness, not UI framework novelty. The directive requires research-first, no fabricated claims, and real tests. Option D is the only option that yields a **verified, runnable, tested** synthetic acquisition + processing + storage + ML foundation in this environment while still producing an Android project aligned with official BrainFlow Android documentation.

### Consequences
- Desktop deliverable is a runnable Python application (`python -m nsc`) with a local web UI.
- Android deliverable is a source-complete Gradle/Kotlin project (`android/`) with documented build steps; APK not built here.
- Shared cross-platform contract is the **NSC data model/schema** (JSON/CSV/BIDS-inspired bundle), not shared UI code.
- Flutter remains a future option if/when a verified BrainFlow Flutter integration matures and toolchain is available.

---

## AD-002 — Signal source abstraction

### Decision
Define a `SignalSource` interface with implementations:
- `BrainFlowSyntheticSource` (primary): uses `BoardShim` + `BoardIds.SYNTHETIC_BOARD`.
- `SimulatedSignalSource` (fallback): deterministic synthetic generator (sine/noise components) using NumPy; clearly labeled `synthetic_nsc`.

### Rationale
- BrainFlow Synthetic Board is verified on Linux/Python. (SR-011)
- Fallback ensures the app can still demonstrate the pipeline if BrainFlow is unavailable on a target. (Risk R-001/R-011)
- Both are explicitly labeled synthetic.

---

## AD-003 — Processing stack

### Decision
Use BrainFlow `DataFilter` for DSP operations where available (detrend, bandpass, bandstop, environmental noise removal, Welch PSD, band power). Use NumPy for simple statistics/feature math. Do not use MNE at runtime.

### Rationale
- BrainFlow DataFilter is available in the same package as acquisition and is documented. (SR-003, SR-011)
- BrainFlow also has Android presence (same conceptual API family), supporting future portability. (SR-005)
- MNE is desktop-only and heavy. (SR-016)

---

## AD-004 — Data model / storage

### Decision
Use a local-first filesystem store:
- `data/experiments/<experiment_id>/manifest.json` (metadata)
- `raw.csv` (raw samples; immutable)
- `events.json` (markers/events)
- `processed/<name>.csv` (derived outputs)
- `features/<name>.csv` (feature tables)
- `exports/` (CSV bundles / BIDS-inspired bundle)

CSV is used for inspectable tabular data; JSON for metadata.

### Rationale
- Simple, offline, transparent, easy to test. (Directive)
- Avoids premature DB complexity.
- Preserves raw/derived separation.

---

## AD-005 — Export format

### Decision
v0.1 exports:
- CSV (raw/processed/features/events) — always.
- JSON manifest/metadata — always.
- BIDS-inspired bundle (directory with `dataset_description.json`, `eeg.json`, `channels.tsv`, `events.tsv`, `README`) — best-effort metadata mapping.

No native EDF/BDF/BrainVision binary writer in v0.1.

### Rationale
- BIDS recommends EDF/BrainVision, but binary export correctness is risky without dedicated libs and validation. (SR-017, SR-018, SR-019)
- CSV+JSON is inspectable and loss-minimizing for NSC's own schema.
- "BIDS-inspired" is an honest claim; full BIDS compliance is not claimed.

---

## AD-006 — UI

### Decision
Local web UI (static HTML/CSS/JS) served by Python stdlib `http.server` from the NSC package. No frontend build step, no npm runtime deps.

### Rationale
- Works offline on Linux/Windows/macOS with Python. (SR-022)
- Responsive layout adapts to desktop/mobile screen sizes.
- Avoids tkinter absence and heavy GUI deps.
- Keeps the scientific core independent of the UI.

---

## AD-007 — Android project

### Decision
Provide `android/` Kotlin/Gradle project modeled after official BrainFlowAndroidTest. It includes:
- manifest with BLE permissions (`BLUETOOTH_SCAN` neverForLocation, `BLUETOOTH_CONNECT`), minSdk 31, target modern SDK.
- BrainFlow AAR dependency instruction (`app/libs/brainflow-android.aar`).
- Synthetic-board acquisition/monitoring skeleton and NSC data-model-aligned metadata classes.
- README with build steps.

Do not claim it was built in this sandbox.

### Rationale
- Official BrainFlow Android path is documented. (SR-005, SR-006)
- Sandbox cannot build Android. (SR-022)
- Source-complete skeleton is more useful than no Android artifact.

---

## AD-008 — ML baseline

### Decision
Implement a small scikit-free baseline (NumPy + Python stdlib) logistic-regression/nearest-centroid style or simple deterministic classifier? Prefer NumPy-only logistic regression or even simpler threshold baseline plus a scikit-learn-compatible style split; but scikit-learn is not installed. 

Use NumPy for a simple, transparent baseline classifier (logistic regression via gradient descent) and standard metrics. No scikit-learn dependency.

### Rationale
- Keeps deps small and installable.
- Makes math auditable.
- Sufficient for a reproducible synthetic-label baseline.

---

## AD-009 — Naming / claims in UI

### Decision
All UI screens show a persistent "SYNTHETIC / RESEARCH PROTOTYPE" badge when using synthetic sources. No medical or mind-reading language.

### Rationale
- Directive and scientific integrity requirement. (R-006, R-015)