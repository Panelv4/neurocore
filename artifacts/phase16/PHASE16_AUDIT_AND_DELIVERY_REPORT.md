# Phase 16 / NeuroCore 2.0 — Audit + Delivery Report (honest, partial)

## Scope of this execution pass
This pass was executed autonomously in one session against the master directive. It does **not** complete all 12 phases. It delivers a real, tested slice: audit + STDP plasticity implementation + memory experiment harness + real experiments (including negative results) + Phase 15 boundary test results. No fabricated results.

## Stage A — Repository Audit (grounded in code)

### Starting point
- Branch: `arena/e156fec1-neurocore` (active). Starting HEAD for this pass: `202d3e8`.
- Existing stack: synthetic LIF/ALIF spiking simulator (`neurocore/simulator/engine.py`), observation gateway with forbidden-field leakage guard, decoder package (rate-centroid/softmax/reward/temporal baselines), experiment controller, measurement/recorder, storage, API server, NSC integration modules.
- Existing tests: `tests_neurocore/` (32 tests passing before this pass) + `tests/` NSC suite (7 env-dependent failures due to missing BrainFlow/spectral stack in venv; not caused by this pass).

### Actual capabilities (from source)
- **Neuron models:** LIF and ALIF implemented (Euler integration, threshold/reset/refractory/adaptation). No Izhikevich/Hodgkin-Huxley backends.
- **Synapses:** fixed random sparse excitatory/inhibitory connections, conductance-like current injection, fixed delays, per-trial state reset but **weights persisted on Simulator instance**. No plasticity rule.
- **Encoding:** `LinguisticEncoder` inside simulator (artificial char-pulse current encoding). Mapping modes `fixed_global` / `run_randomized_shared` / `topology_randomized` (Phase 11 hardening). Not biological language.
- **Learning:** `neurocore/learning/__init__.py` was empty. No STDP/synaptic plasticity. Decoder-side reward modulation existed, but not network synaptic learning.
- **Memory:** no memory subsystem.
- **Analysis/visualization packages:** not present as dedicated modules (only ad hoc scripts/artifacts).
- **Validation/benchmarking:** Phase 10-15 scripts/results existed (synthetic). Leakage controls/gateway present; known gap remained in feature filtering in `extract_observation_sequence`.
- **Scientific limitations:** synthetic only; no real EEG/brain data; no biological validation; no attractor memory; no pattern-completion proof; input-encoding confounds must be controlled.

### Key defects/weaknesses identified
- No synaptic plasticity (core blocker for the directive's learning/memory claims).
- No memory experiment module.
- Empty learning package.
- Feature_set filtering gap in `extract_observation_sequence` (legacy known gap; not fixed in this pass).
- Homeostasis not integrated into simulation loop.
- No Izhikevich/HH backends.
- NSC tests depend on BrainFlow in this env.

## What was implemented (real, tested)

### 1) STDP synaptic plasticity (Phase II slice)
- Added `PlasticityConfig` to `neurocore/simulator/engine.py` (default **disabled** to preserve legacy behavior).
- Implemented **trace-based online STDP** in the simulation loop (pre/post traces, exponential decay, pair-rule potentiation/depression, per-synapse sign-preserving clipping).
- Added synapse index maps, `get_synaptic_weights()` / `set_synaptic_weights()`.
- Added plasticity metadata to trial result (`plasticity_enabled`, weight stats, update count).
- Added `neurocore/learning/stdp.py` (STDPConfig, `stdp_pair_delta`, equation docs) and `neurocore/learning/homeostasis.py` (simple rate-homeostatic scaling helper).

Files: `neurocore/simulator/engine.py`, `neurocore/learning/stdp.py`, `neurocore/learning/homeostasis.py`, `neurocore/learning/__init__.py`.

### 2) Associative memory experiment harness (Phase III slice)
- Added `neurocore/memory/associative.py` with `AssociativeMemoryExperiment`.
- Protocol: baseline (plasticity off) -> learning (STDP on, repeated stimuli) -> retention interval (plasticity off, neutral stimulus) -> retrieval probe -> control (same protocol, plasticity off).
- Metrics: cosine-similarity retrieval accuracy/margin, synaptic weight change L2/mean-abs, retention drift L2.
- Memory is measured as network/synapse dynamics, not an external text store.

Files: `neurocore/memory/__init__.py`, `neurocore/memory/associative.py`.

### 3) Tests
- Added `tests_neurocore/test_phase16_stdp_memory.py` (5 tests): STDP pair-rule sign, plasticity-disabled preserves weights, STDP changes weights + bounds respected, correlated-input weight change, associative-memory experiment runs/reports.
- Executed:
  - `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore/test_phase16_stdp_memory.py -v` => **5 passed**.
  - `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` => **37 passed**.
  - `PYTHONPATH=. .venv/bin/python -m pytest tests tests_neurocore -q` => **50 passed, 1 skipped, 7 failed** (all 7 failures are pre-existing/environment NSC tests in `tests/test_features.py` and `tests/test_processing.py`; BrainFlow/spectral dependency missing in venv; no neurocore regressions).

## Real experiments run (this pass)

### E1. STDP synaptic-change sanity (real)
- Config: 40e/10i, 500ms, pulse_current_nA=30, background 8Hz, STDP enabled.
- 5 trials: 417 total spikes, 4465 weight updates, weight delta L2 = 2.3003. Confirms STDP applies online and changes synapses.

### E2. Associative retrieval experiment (real, negative/inconclusive)
- 5 stimuli (`cat,dog,sun,fish,tree`), 60e/15i, topology-randomized mapping, 3 seeds, STDP on.
- Result: baseline/learned/control retrieval accuracy all 1.0 (ceiling). Weight change L2 mean 1.360; retention drift 0.0 (plasticity off during retention).
- Interpretation: synapses changed, but retrieval identity metric was already at ceiling without learning. **No learning-dependent memory improvement demonstrated by this metric.**

### E3. Partial-cue retrieval (real, negative/inconclusive)
- 5 stimuli (`apple,grape,brick,crane,flame`), 2-char cues, 3 seeds.
- Mean accuracy: no-plasticity 0.800 vs STDP 0.767. One seed worse with STDP.
- Interpretation: **negative/inconclusive** for learning-dependent associative memory under this architecture/protocol. Stimulus-driven encoding dominates responses; STDP alone did not improve partial-cue retrieval.

Artifacts: `artifacts/phase16/phase16_memory_results.json`, `artifacts/phase16/phase16_partial_cue_results.json`.

## Phase 15 boundary sentence test (completed, real)
Bigger/broader boundary test (complete sentences) finished during this pass. Dashboard: port 8765 (pinned), `web/phase13_dashboard/index.html`.

- Scale: 6 combos × 6 runs × 8 topologies (5 train/1 val/2 test) × 10 sentences × 10 trials = 28,800 trials (+ 100-rep shuffled control = 28,900 logged). 600ms, 1ms dt.
- Boundary sets: order-swap, negation, question/statement, tense, length (+ A_fixed reference for order-swap).

| Set / condition | Pop-inv full | Neuron-index | Total activity | Distrib shape | Temporal summary | Input-stats coarse/charfreq/full |
|---|---:|---:|---:|---:|---:|---:|
| order_swap / C | 0.712 ± 0.089 | 0.367 ± 0.071 | 0.143 | 0.164 | 0.839 | 0.5 / 0.5 / 1.0 |
| negation / C | 0.617 ± 0.076 | 0.283 ± 0.020 | 0.138 | 0.125 | 0.738 | 1.0 / 1.0 / 1.0 (confounded) |
| question_statement / C | 0.654 ± 0.093 | 0.318 ± 0.065 | 0.113 | 0.132 | 0.820 | 0.5 / 0.5 / 1.0 |
| tense / C | 0.507 ± 0.076 | 0.223 ± 0.067 | 0.142 | 0.178 | 0.633 | 0.9 / 1.0 / 1.0 (confounded) |
| length / C | 0.730 ± 0.064 | 0.351 ± 0.090 | 0.228 | 0.253 | 0.835 | 1.0 / 1.0 / 1.0 (confounded) |
| order_swap / A fixed (ref) | 0.919 ± 0.022 | 0.993 ± 0.009 | 0.398 | 0.488 | 0.938 | 0.5 / 0.5 / 1.0 |
| Shuffled-label control | 0.102 ± 0.064 (p95 0.202) | - | - | - | - | chance 0.10 |

Readout (honest): clean boundary controls (order-swap, question/statement) show above-chance pop-inv temporal signal under topology randomization but remain below fixed-mapping reference and are variable; negation/tense/length are input-stat confounded. No semantic/EEG/mind-reading claim.

Artifacts: `artifacts/phase13_live/PHASE15_BOUNDARY_RESULTS.json`, `PHASE15_BOUNDARY_FULL_RESULTS.json`, `phase15_run.log`.

## What was NOT completed (remaining work)
- Izhikevich / Hodgkin-Huxley backends.
- Full homeostasis integration in simulation loop (only helper added).
- Reward-modulated STDP / BCM / structural plasticity / metaplasticity.
- Pattern-completion attractor memory, Hopfield-like associative memory, working-memory persistent-activity protocol.
- `extract_observation_sequence` feature_set filtering gap.
- Information-theory/representation analysis package (mutual info, entropy, RSA, etc.).
- Formal benchmark suite + ablations.
- Biological validation against Brian2/NEST/NEURON/experimental data.
- Visualization package (raster/weight evolution/state-space as reusable modules).
- Full docs set (math spec, neuron-model spec, reproducibility guide, roadmap).
- Flagship experiment showing *positive* learning-dependent memory improvement (current result is negative/inconclusive).

## Git / reproducibility
- Work on `arena/e156fec1-neurocore` only.
- This pass will be committed with tests listed above.
- Running Phase 15 process was not interrupted; it completed successfully.

## Honest conclusion
The repo now has a real, tested STDP mechanism and a real memory-experiment harness. The key scientific result from this pass is **negative/inconclusive** for learning-dependent associative retrieval under the current protocol/architecture: STDP changes weights, but does not improve retrieval over no-plasticity controls in the tested setups. That is a useful, honest baseline for the next iteration (needs a task/architecture where plasticity is causally useful: e.g. associative pairing, attractor dynamics, partial-cue completion with recurrent potentiation).
