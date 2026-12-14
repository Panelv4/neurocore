# Phase 17 — Initial Architecture Audit

## Scope / starting state
- Repo: `Panelv4/neurocore`, branch `arena/e156fec1-neurocore`, HEAD at audit start: `4e69d50` (confirmed).
- Audit basis: direct source inspection (`neurocore/simulator/engine.py`, `neurocore/learning/*`, `neurocore/memory/*`, `neurocore/observation_gateway/gateway.py`, decoder/experiments/evaluation, Phase 10–16 scripts/artifacts).

## Execution lifecycle (actual)
1. `Simulator(config)` builds fixed random connectivity (exc/inh populations, sparse random E/I synapses with delays) and a `LinguisticEncoder` (char-pulse current pattern). Weights are stored on the simulator instance (`self.syn_w`).
2. `run_trial(stimulus, trial_id, trial_seed)` resets membrane potentials, refractory timers, adaptation, and synaptic current buffer **per trial**. It generates stimulus current from the encoder + background Poisson-like current, simulates LIF/ALIF steps, propagates delayed spikes, optionally applies trace-based STDP, and returns `TrialResult` (internal, includes stimulus label/metadata).
3. `export_observation(trial, modality)` filters to an allowlist and strips forbidden fields (`stimulus/label/seed/config/connectivity/weights/...`).
4. Decoders/evaluation consume observation only; controller compares predictions to ground truth.

## Key findings (relevant to Phase 17)

### Recurrent connectivity
- **Yes, recurrent connections exist in structure**: connections are sampled randomly among all neurons (`targets = rng.random(n) < p_exc/p_inh` excluding self). There is no feedforward layer separation. This is a random recurrent E/I network.
- **But functionally feedforward-dominated by input**: stimulus current is injected into input neurons every trial; after stimulus pulses end, activity decays quickly in tested configs (Phase 16 pairing: late-window cue-only probe rate 0.0 Hz). No evidence of self-sustaining attractors in current default regime.

### STDP boundary / traces
- **Within-trial only.** In `run_trial`, STDP traces are initialized to zeros each trial (`pre_trace=zeros`, `post_trace=zeros`) and decay only inside the trial loop. Cross-trial spike timing is invisible to STDP.
- **Weights persist across trials** on `self.syn_w` (good for learning accumulation), but temporal pairing cannot span trials.
- STDP rule: trace-based pair rule with pre-before-post potentiation / post-before-pre depression, sign-preserving clipping by synapse class. No eligibility trace/modulatory signal.

### Neuron state persistence
- **No persistent membrane/adaptation state across trials.** `v`, `refractory_until`, `adaptation` are reset every trial. This blocks persistent-activity working-memory protocols.
- Synaptic delay buffer is also per-trial.

### Encoder / shortcut risk
- Encoder is deterministic given (stimulus, seed/mapping_seed, mode). `fixed_global` has global char-index structure (known shortcut risk; Phase 11/12 documented). `topology_randomized` removes fixed global neuron-index mapping.
- Encoder is inside simulator boundary (not exposed through gateway). Decoder sees only observation features.
- Stimulus identity is not directly in observation (gateway blocks it). But representation can still carry encoding-structure shortcuts; input-stats baselines remain necessary.

### Memory metrics
- Current Phase 16 metrics (cosine similarity of population-rate patterns, retrieval accuracy by nearest template) are simple and can be ceilinged when stimulus-driven responses are already separable.
- They do not measure pattern completion, attractor persistence, partial-cue recall, compositional generalization, or causal dependency on plasticity beyond simple controls.

### Leakage / control status
- Gateway allowlist/forbidden-field checks exist. Phase 12 leakage audit reported no forbidden fields.
- Known gap: `extract_observation_sequence` accepts `feature_set` but does not enforce it (mostly aggregate already; still a contract gap).
- No process-isolated blind scoring manifests.

## Actual limitations blocking Phase 17 goals
1. **No cross-trial STDP traces/state** -> cannot learn associations across trial boundaries.
2. **No persistent membrane state option** -> cannot test persistent-activity working memory.
3. **No sustained attractor regime demonstrated** -> pattern completion/spontaneous recall unlikely in default config.
4. **No pairing protocol suited to causal recall** (current pairing gave 0 late-window activity).
5. **No compositional/context/continual-learning experiment harness**.
6. **No representation/information-theory analysis module** (entropy/MI/RSA/state-space) as reusable code.

## Planned minimal architectural changes (backward compatible)
- Add optional `persistent_traces` / `persistent_state` / `reset_state_on_trial` controls in simulator/plasticity config (default preserves current behavior).
- Add optional within-simulator sequence/pair trial helper (or explicit state-carry API) for cross-trial associative training.
- Add recurrent-regime diagnostics (activity persistence after input removal).
- Add Phase 17 experiment scripts with matched controls and negative-result reporting.
