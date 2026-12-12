# NeuroCore Documentation Map

This repository contains two related but different workstreams:

1. **NSC 0.1.0 (Neural Signal Catcher)** — the earlier synthetic EEG-style capture/processing/export prototype.
   - Docs remain in `docs/` root (e.g. `docs/SOURCE_REGISTER.md`, `docs/RESEARCH_FINDINGS.md`, etc.).
   - Code: `nsc/`, `tests/`, `android/`.

2. **NeuroCore (this directive)** — the hidden neural-simulation + independent AI-decoder research platform.
   - Required directive docs are in `docs/neurocore/` to avoid filename collisions with the NSC docs.
   - Code: `neurocore/`, `tests_neurocore/`.

## NeuroCore required docs

- `docs/neurocore/SOURCE_REGISTER.md`
- `docs/neurocore/RESEARCH_FINDINGS.md`
- `docs/neurocore/ARCHITECTURE_DECISIONS.md`
- `docs/neurocore/SCIENTIFIC_REQUIREMENTS.md`
- `docs/neurocore/MEASUREMENT_MODALITIES.md`
- `docs/neurocore/EXPERIMENT_PROTOCOL.md`
- `docs/neurocore/DATA_SCHEMA.md`
- `docs/neurocore/RISK_REGISTER.md`
- `docs/neurocore/VALIDATION_PLAN.md`
- `docs/neurocore/DEVELOPMENT_ROADMAP.md`

## Process note (deviation)

The directive requested research/docs before major implementation. In this session a small NeuroCore prototype was implemented before these docs were finalized (process deviation). The docs below are therefore written to document the research basis, the actual implementation choices, verification status, and remaining gaps honestly. No claim in these docs should be read as evidence beyond the recorded verification status.
