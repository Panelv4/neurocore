# Raw Predictions (Phase 12)

Per-trial prediction rows were not saved individually during the Phase 12 run (the runner stored aggregate metrics + confusion matrices per run/model/feature-set to limit artifact size during the 30-min run).

Equivalent raw evidence is available in:
- `artifacts/phase12/ENCODER_CONDITION_RESULTS.json` — full per-run results including confusion matrices, per-class precision/recall/F1, and CIs for every model/feature-set/condition.
- `artifacts/phase12/RAW_PREDICTIONS_SUMMARY.json` — compact per-run confusion matrices and per-class metrics extracted for all held-out evaluations.
- `scripts/run_phase12_validation.py` — deterministic script (seeds in `CONFIG_SNAPSHOT.json`) to regenerate per-trial predictions.

This is documented explicitly; no per-trial rows were fabricated.
