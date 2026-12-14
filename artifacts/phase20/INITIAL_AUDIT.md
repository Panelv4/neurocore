# Phase 20 Initial Audit (code-truth)

**Date:** 2026-12-14 (UTC)  
**Branch:** `arena/e156fec1-neurocore`  
**Starting HEAD (verified):** `3cad58549aa1674571489c23848c695f4b648931` (`git rev-parse --short HEAD` => `3cad585`)  
**Working tree at audit start:** local uncommitted edit in `neurocore/simulator/engine.py` (Phase 20 slow-synapse attempt, untested) plus untracked `artifacts/phase19/*.log` only.

## 1. Current architecture (actual)

- **Simulator core:** `neurocore/simulator/engine.py` (single-file LIF/ALIF simulator).
  - Models: `LIFModelConfig`, `ALIFModelConfig` (Euler update, 1ms dt default).
  - Synapses: current-based instantaneous jump into a per-delay-step buffer (`syn_buffer`), random sparse E/I connectivity built at init. No conductance model, no slow/NMDA state.
  - Plasticity: trace-based pair STDP (optional, default off) with persistent weights on `Simulator`; optional persistent traces (`persistent_traces` flag). No in-loop homeostasis.
  - State: membrane/adaptation/refractory reset per trial by default (`reset_state_each_trial=True`); optional persistence (Phase 17).
  - Stimulus: hash/char-index linguistic encoder -> input current pulse into first `input_neurons`; background Poisson-like current.
  - Output: `TrialResult` with full membrane/current traces, spike times/counts, population rate, LFP proxy, metadata.
- **Learning:** `neurocore/learning/{stdp.py,homeostasis.py}` (helper modules exist; homeostasis not wired into engine loop).
- **Memory harness:** `neurocore/memory/{associative.py,pairing.py}` (within-trial pairing / associative probe; cross-trial persistence option exists but prior phases showed no target-specific retrieval gain).
- **Gaps / limitations (confirmed):** no slow/NMDA-like synaptic state; no in-loop homeostatic control; no topology options beyond random; no attractor/regime validation; no state-observation/settling API beyond raw traces; `extract_observation_sequence` not feature_set-filtered (`neurocore/observation_gateway/gateway.py`); no Izhikevich/HH backends; no Brian2/NEST/NEURON validation; no formal benchmark package.

## 2. Why Phase 19 dynamics/memory behaved as observed (evidence-grounded)

Phase 18/19 real campaigns (artifacts committed at `3cad585`) showed:
- Fast current-based synapses + no slow excitation => post-stimulus activity decayed to quiet in tested ranges (A01-A12 all quiet/decaying; C01 decayed).
- STDP changed weights (E07 positive dW) but retrieval remained at chance vs controls (M01/G09 A=B=C; G05 randomized > learned) => weight change did not produce stimulus-specific persistent readout.
- No sustained attractor regime observed; selectivity absent (B01, F family null).

Mechanistic diagnosis: single-timescale fast synapses provide no recurrent slow positive feedback to maintain activity after input offset; no in-loop homeostasis to stabilize non-zero fixed points; random topology/no assemblies/no WTA structure; STDP not coupled to a persistent attractor state.

## 3. Phase 20 implementation targets (this pass)

Implemented as modular, opt-in, backward-compatible engine changes (defaults preserve legacy):
1. **Slow synaptic dynamics (excitatory/inhibitory):** exponential slow current state with configurable tau/fraction; charge-normalized mode (default when enabled) preserves per-spike charge; raw mode available for explicit tuning. *Current-based exponential, not voltage-dependent NMDA conductance.*
2. **In-loop homeostasis:** per-neuron threshold adaptation (`homeostasis_in_loop`) driven by exponential firing-rate estimate toward target; bounded offset. *Intrinsic plasticity, not synaptic scaling.*
3. **Configurable topology:** `TopologyConfig` with `random` (default) and `clustered_ei` (clustered excitatory/inhibitory connectivity multipliers).
4. **State/metadata observability:** trial metadata records slow/homeostasis/topology activation and homeostasis offset stats; cluster assignments stored on simulator.

Not implemented in this pass (explicit): voltage-dependent NMDA conductance, synaptic scaling in-loop, STDP consolidation/eligibility traces, Izhikevich/HH backends, Brian2/NEST/NEURON cross-simulator validation, full representation/benchmark suite. These remain gaps.

## 4. Validation plan

- Unit/regression tests: existing 39 tests + new Phase 20 mechanism tests.
- >=40 real validation experiments (machine-readable JSON) covering baseline regression, slow-synapse behavior, homeostasis, topology structure, attractor/persistence investigation, and causal ablations/controls.
- Honest report separating implementation from demonstrated behavior.
