# NeuroCore Risk Register

Date: 2026-12-11

| ID | Risk | Impact | Likelihood | Mitigation | Status |
|---|---|---|---|---|---|
| NC-R-001 | Process deviation: prototype implemented before full research/docs | Weak traceability; trust risk | High (already happened) | Wrote docs after the fact with explicit deviation notes and verification statuses | Mitigated (documented) |
| NC-R-002 | Decoder leakage via observation payload | Invalid scientific claims | Medium | Gateway allow/deny design; forbidden-field list; automated leakage tests | Mitigated (prototype tests) |
| NC-R-003 | Same-config split misreported as generalisation | Overstated capability | High | Explicit `within_config` vs `held_out_config` modes and UI/report notes | Mitigated |
| NC-R-004 | Simulated LFP/EEG proxy interpreted as real EEG | Scientific misinformation | Medium | Explicit "synthetic proxy" labels and modality limits in docs/UI | Mitigated (documentation/UI) |
| NC-R-005 | Custom NumPy simulator lacks biological fidelity/standard validation | Limited realism | High | Documented as abstraction; Brian2/NEST identified as next candidates | Open |
| NC-R-006 | Feature vectors depend on neuron count/measurement shape | Cross-config failures | Medium | Held-out config keeps neuron count fixed; decoders pad/truncate defensively | Partially mitigated |
| NC-R-007 | JSON storage scales poorly for large recordings | Performance/memory limits | Medium | Small prototype only; chunked/binary format deferred | Open |
| NC-R-008 | UI visualization is simplified (not full network biophysics) | Misinterpretation | Medium | Uses actual simulation data; labeled as simplified network view | Partially mitigated |
| NC-R-009 | No browser-automated UI screenshot/E2E in sandbox | Unverified visual UX | Medium | API smoke tests; manual code path; local run instructions provided | Open |
| NC-R-010 | Reward-modulated decoder mistaken for biological STDP | Overclaim | Medium | Named decoder-side reward update; documented as not simulator synaptic STDP | Mitigated |
| NC-R-011 | Dataset contains labels (needed for eval) and could be misused | Leakage in misuse | Medium | Explicit manifest note; controller/decoder separation in code; no label in observation payload | Partially mitigated |
| NC-R-012 | Small test sizes may miss edge cases | False confidence | Medium | Added unit/integration/API smoke tests; more stress tests needed | Open |
