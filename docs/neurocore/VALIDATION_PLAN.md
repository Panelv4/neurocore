# NeuroCore Validation Plan

Date: 2026-12-11

## Validation layers

### 1. Unit tests (automated)

- Simulator
  - generates non-empty dynamics
  - same stimulus can vary across trial seeds
  - deterministic replay with same seed/config
- Observation gateway
  - forbidden fields absent
  - stimulus/label/seed not present in observation payload
  - modality filtering hides membrane/synaptic state where required
- Decoders
  - random/majority/centroid/softmax/reward-modulated predict valid labels
  - reward-modulated update runs after feedback
- Storage
  - dataset save/load/verify
  - export/import roundtrip
  - tamper detection fails integrity check
- Runner
  - comparison experiment returns metrics
  - held-out config mode records different test config and evaluation mode

### 2. Integration tests (automated)

- End-to-end experiment: simulate -> gateway -> decoders -> metrics report.
- API smoke: `/api/status`, `/api/simulate`, `/api/datasets/generate`, `/api/datasets/get`, `/api/experiment/run`, `/api/experiments`.

### 3. Manual/smoke checks (local)

- Run UI server and confirm pages load.
- Run simulation from UI and confirm visualizer shows actual trial data.
- Run experiment in both `within_config` and `held_out_config` modes.
- Generate dataset and verify export.

## Evidence recorded

- `tests_neurocore/` automated tests: PASS (see test run in session).
- Existing NSC tests: PASS (no regression).
- Local API smoke: PASS (direct endpoint smoke earlier in session).

## Known validation gaps

- No browser screenshot/E2E automation.
- No long-run stability/performance benchmark.
- No biological validation.
- No cross-backend simulator equivalence test (Brian2/NEST not integrated).
- Held-out config generalisation tested only on small synthetic setups.
