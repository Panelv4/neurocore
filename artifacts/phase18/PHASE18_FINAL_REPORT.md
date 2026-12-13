# Phase 18 — Final Report (Attractor / Associative Memory / Pattern Completion Investigation)

## 0. Execution summary (honest)
- **Starting HEAD:** `d56d430` (`arena/e156fec1-neurocore`)
- **Ending HEAD:** recorded at push time (this commit)
- **Scope completed:** audit, dynamics parameter sweep, A/B/C causal associative-memory experiment, reproduction of Phase 17 negative baseline, tests. 
- **Scope not completed:** full attractor-formation mechanism suite, pattern-completion benchmark battery across corruption levels, RSA/MI/state-space analysis toolkit, Brian2/NEST comparison, large multi-condition capacity/interference study. Reason: core dynamics limitation (no self-sustaining attractor regime found) made the planned attractor/completion program scientifically premature to scale; results are reported as negative/limiting.

## 1. Audit
See `artifacts/phase18/INITIAL_ARCHITECTURE_AUDIT.md`.
Key finding: recurrent E/I connectivity exists structurally, but in tested regimes activity is input-dominated and decays after stimulus; no self-sustaining attractor regime found.

## 2. Dynamics parameter sweep (Track A)
Artifact: `artifacts/phase18/parameter_sweeps/dynamics_sweep.json`
Script: `/tmp/phase18_dynamics_sweep.py` logic reproduced in artifact summary.

- 288 configs swept (n_exc 80/120, w_exc 2.5–5.5, w_inh -2.5–-4.5, p_exc 0.1–0.3, bg 4/8 Hz, noise 0.8/1.5, 1000ms, dt 1ms).
- **Regime counts:** quiet=288 (tail 750–1000ms mean < 0.1 Hz by classifier). No persistent/saturated regimes found.
- Targeted follow-up probes (w_exc up to 10, w_inh down to -1.5, p_exc 0.4, bg 15 Hz, noise 2.0) also showed no sustained 300–500ms post-stim activity.
- Manual probe example (80e/20i, w_exc 3.5, w_inh -3.0, bg 12 Hz): cue-only late window (150–400ms) mean rate 0.0; compound late mean 0.293 Hz; rest late 0.0.

**Interpretation:** with current current-based delayed synaptic LIF model, random E/I recurrent connectivity did not produce self-sustaining stimulus-independent attractor activity in tested ranges. This blocks literal attractor persistence/pattern completion after input removal.

## 3. Baseline reproduction (Phase 17)
Phase 17 cross-trial persistent-trace pairing (reported in `artifacts/phase17/phase17_cross_trial_pairing_results.json`) was negative: off accuracy 0.111, on 0.111, margins unchanged; weights changed.

## 4. Causal A/B/C associative-memory experiment (Tracks C/E/F minimal)
Artifact: `artifacts/phase18/causal_validation/abc_results.json`

### Design
- Associations (4): cat→dog, sun→ice, red→car, big→hat.
- Conditions (matched seeds/config/exposure): **A** STDP on (persistent traces, cross-trial), **B** plasticity off, **C** STDP on but shuffled cue-target compounds.
- Network: 80e/20i, 400ms, dt 1ms, topology_randomized encoding (mapping_seed per run), p_exc 0.2 p_inh 0.15, w_exc 3.0 w_inh -3.0, bg 6 Hz, noise 1.0.
- Training: 15 reps per compound. Retention: 5 neutral trials (plasticity off). Probe: cue only, 4 reps.
- Metric: nearest-target-template cosine (reference templates from no-plasticity reference sim), plus margin and cue→correct-target cosine.
- Seeds: 11,22,33,44,55 (5 independent).

### Results (per-seed accuracy, A / B / C)
- seed 11: 0.0 / 0.0 / 0.0
- seed 22: 0.25 / 0.25 / 0.25
- seed 33: 0.25 / 0.25 / 0.25
- seed 44: 0.0 / 0.0 / 0.0
- seed 55: 0.0 / 0.0 / 0.0

### Aggregate
| Condition | Mean acc | Std acc | Mean margin | Mean cos(target) | Mean weight ΔL2 |
|---|---:|---:|---:|---:|---:|
| A STDP | 0.100 | 0.122 | 0.166 | 0.137 | 7.76 |
| B No plasticity | 0.100 | 0.122 | 0.165 | 0.137 | 0.00 |
| C Shuffled | 0.100 | 0.122 | 0.168 | 0.137 | 8.18 |

- A−B accuracy mean diff: **0.0** (all seeds 0.0)
- A−C accuracy mean diff: **0.0** (all seeds 0.0)

**Interpretation:** STDP changed synaptic weights substantially but produced **no measurable learning-dependent retrieval advantage** over no-plasticity or shuffled-association controls. This supports H2/H3 (negative). The cue-evoked pattern remained cue/input-dominated.

## 5. Causal conclusion
**No causal learning-dependent associative retrieval demonstrated.** Evidence is negative but controlled:
- A vs B: removes plasticity -> no change.
- A vs C: destroys association structure but keeps plasticity/exposure -> no change.
- Weight changes occurred in A and C, so plasticity was active; effect on retrieval was null.

## 6. Limitations / why not a breakthrough
- No self-sustaining attractor regime found (model/params).
- Readout external (cosine to templates), not intrinsic network action.
- No pattern-completion probe with graded cue corruption could be meaningfully evaluated because post-cue activity collapsed.
- No RSA/MI/state-space toolkit executed this pass.
- No structural plasticity/NMDA-like slow recurrence/homeostatic loop in-sim.
- Small network and limited parameter sweep (not exhaustive).

## 7. Tests
- `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` → **39 passed** (no regressions).

## 8. Recommended Phase 19 direction
1. Add biologically plausible slow recurrent excitation (or NMDA-like current) / conductance synapses to enable sustained activity.
2. Add inhibitory plasticity/homeostasis in-loop to stabilize high-recurrence regimes.
3. Implement intrinsic attractor readout (settling dynamics + population-state classifier with pre-registered readout).
4. Run graded pattern-completion (10-90% cue corruption) only after a sustained regime is demonstrated.
5. Add RSA/MI/representational drift analysis as reusable code.
6. Keep A/B/C + shuffled + seed-matched controls mandatory for any positive claim.
