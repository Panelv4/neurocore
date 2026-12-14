# Phase 18 — Initial Architecture Audit

## Starting state
- Branch: `arena/e156fec1-neurocore`
- Starting HEAD: `d56d430` (confirmed)
- Baseline tests: 39 passed (`tests_neurocore`, Phase 17 end)

## Architecture inspected
- `neurocore/simulator/engine.py`: LIF/ALIF simulator, random sparse E/I connectivity, delayed synaptic current buffer, trace-based STDP (optional), persistent traces/state options (Phase 17), LinguisticEncoder (char-pulse current injection).
- `neurocore/learning/{stdp,homeostasis}.py`: STDP config/helper; homeostasis scaling helper (not wired into loop).
- `neurocore/memory/{associative,pairing}.py`: associative retrieval and within-trial pairing experiments.
- `neurocore/observation_gateway/gateway.py`: allowlist/forbidden-field export.
- Phase 10–17 artifacts/scripts.

## Key architectural facts
1. **Connectivity is recurrent by construction** (random E/I graph, no layer separation) but functionally input-dominated in tested regimes.
2. **Synapses are current-based, delayed, sparse** (`p_exc`/`p_inh`, delay 1-5ms). No NMDA-like slow recurrent currents.
3. **STDP is online trace-based** and can now persist traces across trials (`persistent_traces=True`); weights persist on simulator instance.
4. **State can persist across trials** (`reset_state_each_trial=False`) but synaptic delay buffer is still recreated per trial.
5. **No self-sustaining attractor regime found** in parameter sweep (288 configs, 1000ms trials): all classified quiet at 750-1000ms tail; targeted high-excitation/high-background probes also showed 0 late-window activity after cue offset.
6. **Readout is external** (cosine similarity over observation patterns), not an intrinsic network-level motor/decision readout.
7. **Known gap remains:** `extract_observation_sequence` accepts `feature_set` but does not enforce it.
8. **Gateway leakage controls exist** but no process-isolated blind scoring manifests.

## Competing explanations for Phase 17 negative result (to test)
- No stable/persistent recurrent dynamics (activity dies after input).
- STDP changes weights but not in a task-causal structure.
- Retrieval metric/window mismatched to network behavior.
- Cue input dominates representation, masking learned recurrent completion.
- Association protocol not inducing selective cue->target connectivity.
- Need stronger recurrence / different E/I regime / different plasticity rule.
