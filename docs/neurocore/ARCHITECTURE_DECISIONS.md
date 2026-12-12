# NeuroCore Architecture Decisions

Date: 2026-12-11  
Status: prototype decisions (some implemented before this document was finalized; deviation noted).

## Decision 1 — Simulation engine: custom NumPy LIF/ALIF prototype (selected for v0 prototype)

- **Decision:** Implement a transparent custom LIF/ALIF spiking network in NumPy for the initial prototype.
- **Alternatives considered:**
  - **A. Brian2:** strong documented equation-based spiking simulator (NC-SR-001..004). Rejected for initial prototype due to not-installed dependency/runtime uncertainty in this session and desire for minimal transparent code path; remains preferred candidate for next model-fidelity iteration.
  - **B. NEST:** scalable point-neuron simulator (NC-SR-006). Rejected for initial prototype due to heavier integration/build footprint and no local validation in this environment.
  - **C. PyTorch/JAX neural model:** flexible but would add ML-framework dependency and risk obscuring simulator/decoder boundary. Rejected for initial prototype.
- **Evidence:** NC-SR-001..008, NC-SR-012.
- **Verification status:** PARTIALLY_VERIFIED (prototype runs locally; no Brian2/NEST comparative benchmark).
- **Implication:** Simulator is an abstraction for research workflow testing, not a biologically complete brain model.

## Decision 2 — Strict black-box observation boundary

- **Decision:** Expose simulator output to decoders only through `neurocore/observation_gateway/gateway.py`.
- **Allowed:** modality-filtered measurements (spike counts/rates/population rate/LFP proxy/membrane or synaptic input only when modality permits).
- **Forbidden (blocked by schema/contract):** `stimulus`, `stimulus_label`, `trial_seed`, `config`, `weights`, connectivity, internal state, encoding params.
- **Evidence:** Directive requirement; implemented gateway + tests.
- **Verification status:** VERIFIED_BY_TEST (tests assert forbidden fields absent and label/seed not present in observation).
- **Implication:** Prevents trivial leakage in current code path; does not prove impossibility of all side-channel leakage in future extensions.

## Decision 3 — Decoder-side reward-modulated learning (prototype)

- **Decision:** Implement reward-modulated learning in the decoder (`RewardModulatedDecoder`) as a readout-level three-factor/eligibility-style update after controller feedback.
- **Alternative considered:** Synaptic reward-modulated STDP inside simulator (Brian2-style pattern). Deferred because it couples plasticity to simulator internals and increases leakage/complexity risk.
- **Evidence:** NC-SR-003 (conceptual feasibility), local implementation.
- **Verification status:** PARTIALLY_VERIFIED (code/tests run; not a biologically validated plasticity model).
- **Implication:** Meets feedback-loop requirement; must not be described as biological dopamine-STDP in tissue.

## Decision 4 — Measurement modalities as explicit profiles

- **Decision:** Represent modalities as profiles (`intracellular_sim`, `extracellular_sim`, `lfp_like`) with allowed measurements/notes.
- **Evidence:** NC-SR-009..011; directive.
- **Verification status:** VERIFIED_BY_TEST for profile filtering; PARTIALLY_VERIFIED for scientific realism.
- **Implication:** Prevents claiming neuron-level access from aggregate proxies.

## Decision 5 — Local stdlib API + static UI

- **Decision:** Use Python stdlib `ThreadingHTTPServer` and static HTML/CSS/JS UI.
- **Alternatives considered:** FastAPI/React/Node build. Rejected as unnecessary for prototype and unavailable/extra dependency in environment.
- **Evidence:** Python stdlib docs; local smoke tests.
- **Verification status:** VERIFIED_BY_TEST.
- **Implication:** Real local controls with low dependency surface.

## Decision 6 — JSON file storage with SHA-256 integrity

- **Decision:** Store experiments/datasets/configs as JSON with SHA-256 hashes and manifest.
- **Alternatives considered:** SQLite/Parquet/HDF5. Deferred; JSON is transparent and sufficient for small synthetic datasets.
- **Evidence:** NC-SR-013.
- **Verification status:** VERIFIED_BY_TEST (tamper detection test).
- **Implication:** Not optimized for large-scale arrays; future scaling needs chunked/binary format.

## Decision 7 — Evaluation honesty

- **Decision:** Support `within_config` and `held_out_config` evaluation modes; label within-config as not a cross-config generalisation claim.
- **Evidence:** directive; implemented runner/tests.
- **Verification status:** VERIFIED_BY_TEST.
- **Implication:** Prevents overstating generalisation.

## Decision 8 — Visualization uses actual simulation data

- **Decision:** Visualizer renders recorded spike times, membrane sample traces, population rate, and LFP proxy from simulation results; edges are a sampled structural view from simulator metadata for display only.
- **Evidence:** local code (`_viz_payload`, UI canvas rendering).
- **Verification status:** PARTIALLY_VERIFIED (API/UI smoke and manual code path; no browser screenshot automation in this environment).
- **Implication:** Not decorative animation; but still a simplified rendering, not a full biophysical visualization.
