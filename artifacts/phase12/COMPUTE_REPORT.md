# Phase 12 Compute Report

## Environment

- Platform: Linux sandbox (see `RESULTS_SUMMARY.json` platform field where recorded; Phase 11 ran on same environment class)
- Python: .venv (numpy/scipy/pandas/pytest/brainflow installed)
- No GPU / no torch / no sklearn
- Date: 2026-12-11

## Executed runs

### Main neural simulation matrix (`scripts/run_phase12_validation.py`)

- 7 condition-set combinations:
  - S0_original × Condition C
  - S1_length_matched × Conditions A,B,C
  - S2_anagram_order × Conditions A,B,C
- Per combination: 5 independent runs × 6 topologies/run × 10 stimuli × 20 trials/stim = 6,000 trials
- Total simulation trials: 42,000 (plus small control-generation trials)
- Total elapsed: ~1804 seconds (~30.1 minutes)
- Result: completed; all 7 combos saved incrementally to `ENCODER_CONDITION_RESULTS.json`.

### Input-statistics baselines

- Computed for S0/S1/S2 (no neural simulation). Fast (<2s).

### Negative controls

- Shuffled-label (S1, S2; 100 reps each): ~30s.
- Neuron-identity permutation (S2): included in control run.
- Mathematical permutation-invariance test: <1s.
- Metadata-only control: <1s.

## Not executed (documented)

- 20 independent runs per condition (spec target): not executed; 5 runs used for feasibility. Limitation.
- 8+ topologies per run: not executed; 6 used (same as Phase 11).
- Multiple held-out topologies per run: not executed; 1 held-out topology per run.
- Temporal RNN in main matrix: not executed (runtime budget). Temporal conv ran.
- Full modality/feature-family ablation matrix: not rerun; Phase 11/10 artifacts exist.
- Per-trial raw prediction rows for Phase 12 main matrix: not saved (compact confusion-matrix/per-class summary saved instead).

## Feasibility note

A 20-run × 6-topology × 3-condition × 3-set matrix would be ~4× the executed simulation count (~168,000 trials) plus decoder overhead, estimated ~2 hours in this environment. Feasible in principle but not completed in this session. The 5-run design is the same replication depth as Phase 11 and sufficient to reveal the main confound pattern, but underpowered for narrow CIs on the S2 Condition C effect.
