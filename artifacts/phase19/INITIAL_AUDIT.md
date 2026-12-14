# Phase 19 — Initial Audit

## Starting state
- Branch: `arena/e156fec1-neurocore`
- Starting HEAD: `5c5bf47` (confirmed)
- Tests at start: 39 passed (`tests_neurocore -q`)

## Verified against code
- Simulator: LIF/ALIF, random sparse E/I, delayed current-based synapses, optional trace-based STDP, optional persistent traces/state (defaults off). No slow/NMDA-like synapse currents. No in-loop homeostasis.
- Memory modules: associative + pairing experiments; both previously negative for learning-dependent retrieval.
- Observation gateway: allowlist/forbidden-field export present.
- Phase 17/18 artifacts confirm: no sustained attractor regime found in tested configs; A/B/C causal test null (A=B=C).

## Gaps relevant to Phase 19
- No slow synaptic dynamics mechanism in engine.
- No in-loop homeostasis.
- No attractor-formation/readout framework.
- No RSA/MI/state-space toolkit.
- Experiment registry/infrastructure absent (created this pass).
