# Phase 20 Report — Recurrent Dynamics / Attractor / Memory Substrate (real execution)

**Date:** 2026-12-14 (UTC)  
**Branch:** `arena/e156fec1-neurocore` (only branch used)  
**Starting HEAD (verified):** `3cad58549aa1674571489c23848c695f4b648931` (`git rev-parse --short HEAD` => `3cad585`)  
**Ending HEAD:** see final commit in this report / git log (this work is committed on the same branch).  

## Scope / honesty

This phase implements and validates **computational mechanism changes** in the NeuroCore LIF simulator. It does **not** claim biological equivalence, human-brain emulation, consciousness, or human-like memory. Negative results are reported.

## 1. Code changes (actual)

**Files changed (code):**
- `neurocore/simulator/engine.py` — added opt-in mechanisms (defaults preserve legacy): `TopologyConfig`; slow excitatory/inhibitory exponential synaptic current (`SynapseConfig.slow_*`, charge-normalized by default, raw mode available); in-loop homeostatic threshold adaptation (`PlasticityConfig.homeostasis_in_loop*`); clustered_ei topology wiring in `_build_network()`; metadata reporting for new mechanisms.
- `tests_neurocore/test_phase20_mechanisms.py` — 7 new tests for slow synapse, homeostasis, topology, backward-compat defaults.

**Files added (artifacts):**
- `artifacts/phase20/INITIAL_AUDIT.md`
- `artifacts/phase20/DESIGN_NOTES.md`
- `artifacts/phase20/run_phase20_validation.py` (experiment runner)
- `artifacts/phase20/EXPERIMENT_REGISTRY.json`
- `artifacts/phase20/RESULTS_INDEX.json`
- `artifacts/phase20/SUMMARY.json`
- `artifacts/phase20/raw_results/E20-*.json` (44 files)
- `artifacts/phase20/PHASE20_REPORT.md`

## 2. Mechanisms implemented

| Mechanism | Status | Notes |
|---|---|---|
| Slow excitatory synaptic current (exponential) | Implemented (opt-in) | Current-based; charge-normalized default; raw mode for tuning. Not voltage-dependent NMDA. |
| Slow inhibitory synaptic current | Implemented (opt-in) | Same exponential form. |
| In-loop homeostatic threshold adaptation | Implemented (opt-in) | Per-neuron intrinsic threshold offset toward target rate; bounded; resets per trial. Not synaptic scaling. |
| Clustered E/I topology | Implemented (opt-in) | `clustered_ei` with intra/inter probability multipliers; default `random` preserved. |
| State/metadata observability | Implemented | Trial metadata includes slow/homeostasis/topology flags and homeostasis offset stats. |
| Synaptic scaling / eligibility traces / NMDA voltage dependence | Not implemented | Gaps. |
| Izhikevich/HH backends | Not implemented | Gap (existing LIF/ALIF only). |
| Brian2/NEST/NEURON cross-validation | Not implemented | Gap. |

## 3. Tests (real commands/results)

Commands executed (from `/home/user/neurocore`):

1. `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` (before Phase 20 edits, after initial slow-synapse patch)  
   **Result:** `39 passed in 5.94s`

2. `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` (after charge-normalization fix + homeostasis + topology + metadata)  
   **Result:** `39 passed in 5.22s`

3. `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore/test_phase20_mechanisms.py -v`  
   **Result:** `7 passed in 0.23s`

4. `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` (final, after all code changes)  
   **Result:** `46 passed in 5.29s`

No existing test was modified to hide a regression.

## 4. Validation campaign (real)

**Runner:** `PYTHONPATH=. .venv/bin/python artifacts/phase20/run_phase20_validation.py`  
**Summary (from `artifacts/phase20/SUMMARY.json`):** 44 experiments, 44 completed, 0 failed, total wall 74.861s, Python 3.11.2, Linux-6.1.158+-x86_64-with-glibc2.36.  
**Raw machine-readable outputs:** `artifacts/phase20/raw_results/E20-*.json` (44 files) + `EXPERIMENT_REGISTRY.json` / `RESULTS_INDEX.json` / `SUMMARY.json`.

### Key results (actual)

**A. Baseline / backward compatibility (E20-A1..A5) — PASS (no regression observed)**
- E20-A1 fast-only baseline: mean late rate (600-1000ms) = **0.0 Hz** across 5 seeds (decays after stimulus, as before).
- E20-A2 determinism same seed: identical = **True**.
- E20-A4 default metadata confirms new mechanisms default off (`slow_exc_enabled=False`, `homeostasis_in_loop=False`, `topology_mode=random`).

**B. Slow synapse, charge-normalized (E20-B1..B5) — implemented/stable, no persistence created**
- E20-B1: total-spike ratio slow_norm/fast = **0.9948**; both late rates **0.0 Hz** (5 seeds). Charge-normalized slow current preserves overall charge and does not create runaway.
- E20-B2: max late rate 0.0 over 1500ms (5 seeds), all finite.
- E20-B4: tau sweep (20/50/100/200ms) all late 0.0 (normalized). Temporal spread changes but not enough for persistence under charge-normalized regime.

**C. Raw slow-current sweep (E20-C1..C8, fixed network seed=11, 5 trial seeds) — decay in this network realization**
- C1-C8 all mean late rate **0.0 Hz** (last200 also 0.0). Example C3 (we=2.5,frac=0.2,wi=-3.0,raw): late 0.0, total 51.2 spikes.
- Note: ad-hoc exploration during development showed the same nominal parameter family can be near a bifurcation and produce sustained/saturated activity in other network realizations; the campaign records the fixed-seed result. This indicates regime fragility/sensitivity, not robust attractor formation.

**D. In-loop homeostasis (E20-D1..D6) — mechanism acts; does not by itself yield selective attractor**
- D3 (strong homeostasis, raw slow): mean late **1.02 Hz**, last200 **0.31 Hz**, mean offset **20.52 mV** (homeostasis pulled activity down toward target but did not produce a stable selective persistent state in this config).
- D6 (tuned): mean late **97.37 Hz**, mean offset saturated at **35.0 mV** (cap) — homeostasis insufficient to fully control this raw-drive regime; non-selective elevated activity.

**E. Topology (E20-E1..E6) — structure confirmed**
- E1 clustered_ei (4 clusters): intra exc edges **2110**, inter exc edges **229** (ratio ~9.2). Runs finite.
- E6: clustered n_synapses 3782 vs random 4422 (same base p with multipliers yields different realized structure); both decay with fast-only synapses.

**F. Attractor/persistence investigation (E20-F1..F8) — persistent activity possible in tuned regimes; selective attractor NOT demonstrated**
- F1 random fast baseline: late **0.0**, selectivity 0.0.
- F2 clustered fast: (fast-only) no persistence expected/observed by design.
- F3 clustered + raw slow (no homeostasis): late **500.0 Hz** (saturated), cos_same=cos_diff=1.0, selectivity 0.0 (global saturation, not selective).
- F4 clustered + raw slow + homeostasis (tuned): late **12.43 Hz**, cos_same **0.999**, cos_diff **0.951**, selectivity margin **0.048**, active 126.6/150. **Persistent non-saturated activity observed, but selectivity margin is very small and profiles are highly overlapping (global elevated state with weak stimulus trace).**
- F5 random + same slow/homeostasis: late **211.53 Hz** (much higher / less controlled), selectivity ~0.0. Topology matters for rate/control.
- F6 clustered + slow, no homeostasis: late **499.75 Hz** (saturates) — homeostasis needed to avoid saturation.
- F7 clustered + homeostasis, no slow: late **7.62 Hz**, selectivity **-0.0013** — no slow drive; weak/no selective persistence.
- F8 alt tuned: late **15.47 Hz**, selectivity **0.041** (similar to F4).

**G. Causal ablations / controls (E20-G1..G6) — critical negative controls**
- G1 stimulus vs no-stimulus (same tuned regime as F4): late_stim **12.43 Hz**, late_nostim **16.02 Hz**. **Sustained activity is NOT stimulus-dependent in this regime (spontaneous/background-driven ignition also occurs). This contradicts a stimulus-specific memory-persistence interpretation for F4/F8.**
- G3 homeostasis ablation on saturating regime: no homeostasis 500 Hz vs with homeostasis 317.55 Hz (reduces but does not solve saturation; no selectivity).
- G4 slow ablation: slow_on 12.43 Hz / sel 0.048 vs slow_off 7.62 Hz / sel -0.0013 (slow synapse increases persistence; selectivity remains marginal).
- G5 topology ablation: clustered 12.43 Hz / sel 0.048 vs random 211.53 Hz / sel ~0 (clustered topology helps control regime; not sufficient for selective attractor).
- G6 long-duration stability (3000ms): 600-1000ms **26.39 Hz**, 1000-2000ms **3.01 Hz**, 2000-3000ms **15.76 Hz**. **Activity is not a stable fixed-point attractor; it fluctuates over long windows.**

## 5. Conclusions (evidence-bounded)

**Implemented (code-real):** slow exponential synaptic currents (exc/inh, charge-normalized/raw), in-loop homeostatic threshold adaptation, clustered E/I topology option, mechanism metadata/observability, and 7 new passing tests.

**Demonstrated by real runs:** backward compatibility preserved; normalized slow synapse is stable but does not create persistence; raw slow synapse can create sustained/saturated/global activity depending on parameters; homeostasis can reduce runaway but can also be insufficient or saturated at bounds; clustered topology is structurally real and affects dynamics.

**Not demonstrated:** robust stimulus-specific selective attractor memory, stable fixed-point attractor over long duration, or learning-dependent retrieval improvement. Causal controls show the tuned "persistent" regime is spontaneous/background-ignitable and non-stable over 3s, with only marginal selectivity.

**Why selective attractors still fail (current structure):** (1) slow excitation is global and not coupled to learned cell assemblies; (2) homeostasis is global intrinsic threshold adaptation (not synaptic scaling / competition); (3) no learned E-E assembly strengthening with inhibitory competition sufficient for WTA; (4) stimulus identity is not structurally bound to a dedicated cluster/assembly; (5) regime is fragile near bifurcation (network-seed sensitive).

## 6. Reproducibility

- Tests: `PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q` => 46 passed.
- Campaign: `PYTHONPATH=. .venv/bin/python artifacts/phase20/run_phase20_validation.py` => writes `artifacts/phase20/{EXPERIMENT_REGISTRY.json,RESULTS_INDEX.json,SUMMARY.json,raw_results/*.json}`.
- All campaign configs/seeds are embedded in the runner and recorded in raw JSON.

## 7. Next steps (not executed)

- Add voltage-dependent NMDA-like conductance or biophysically grounded slow synapse variant.
- Add synaptic scaling / E-I balance mechanisms and persistence across trials for homeostasis state.
- Bind stimuli to clusters/assemblies and run Hebbian assembly formation + delayed-cue retrieval with strict controls.
- Add longer sweeps and statistical tests over network realizations (not just trial seeds).
- Implement feature_set-filtered observation extraction gap (`extract_observation_sequence`).
