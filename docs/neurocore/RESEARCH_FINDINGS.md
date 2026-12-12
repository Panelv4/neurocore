# NeuroCore Research Findings

Date: 2026-12-11  
Scope: Phase 0 research for the NeuroCore directive (hidden neural simulator + independent measurement/decoder).  
Method: targeted web research + local prototype tests. This is not exhaustive literature review.

## Process deviation (explicit)

The directive requested research/docs before major implementation. A small NeuroCore prototype was implemented before this document was finalized. This file records findings and the resulting decisions honestly; it does not retroactively make the prototype "research-first".

## Findings

### 1. Spiking simulator options (Brian2 / NEST / custom NumPy)

- **Claim:** Brian2 supports explicit neuron models defined by differential equations, thresholds/reset/refractoriness, and Python-driven simulation workflows.
  - Source URL: https://brian2.readthedocs.io/en/2.9.0/user/models.html
  - Documentation version/date: Brian2 2.9.0 docs (accessed 2026-12-11)
  - Relevant platform: Python
  - Verification status: VERIFIED_DOCUMENTATION
  - Engineering implications: Brian2 is a strong candidate for a more biologically standard spiking model layer (LIF/adaptive/synaptic dynamics). It reduces model-definition risk but adds dependency/runtime/codegen considerations.

- **Claim:** Brian2 has reward-modulated STDP / eligibility-trace example patterns and Poisson/synapse tutorial patterns.
  - Source URL: https://brian2.readthedocs.io/en/2.6.0/examples/frompapers.Izhikevich_2007.html ; https://brian2.readthedocs.io/en/2.9.0/resources/tutorials/2-intro-to-brian-synapses.html
  - Documentation version/date: Brian2 2.6.0 example / 2.9.0 tutorial (accessed 2026-12-11)
  - Relevant platform: Python
  - Verification status: PARTIALLY_VERIFIED
  - Engineering implications: Reward-modulated plasticity is feasible in principle, but implementing it inside the hidden simulator requires careful separation so decoder never sees plasticity internals. For prototype, decoder-side reward update is simpler and lower leakage risk.

- **Claim:** NEST targets large spiking network simulations and is positioned for scalable point-neuron network dynamics.
  - Source URL: https://github.com/nest/nest-simulator
  - Documentation version/date: accessed 2026-12-11
  - Relevant platform: Python/C++/HPC
  - Verification status: VERIFIED_DOCUMENTATION
  - Engineering implications: NEST is plausible for larger-scale future work but heavier to integrate and validate in this constrained environment. Not selected for the initial prototype.

- **Claim:** Simulator benchmark claims require correctness checks; integration method differences can change observed dynamics.
  - Source URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC11537845/
  - Documentation version/date: 2024 (accessed 2026-12-11)
  - Relevant platform: NEST/Brian2/simulator comparisons
  - Verification status: VERIFIED_DOCUMENTATION
  - Engineering implications: Do not select simulator by speed claims alone; document numerical method and validate dynamics. Our custom NumPy LIF uses explicit Euler with documented parameters and deterministic tests.

- **Claim:** A custom NumPy LIF/ALIF prototype can run locally and produce variable, testable spiking dynamics for the NeuroCore pipeline.
  - Source URL: local implementation (`neurocore/simulator/engine.py`)
  - Documentation version/date: this repo, 2026-12-11
  - Relevant platform: Python 3.11 + NumPy 2.4.6 (local venv)
  - Verification status: VERIFIED_BY_TEST
  - Engineering implications: Adequate for a transparent prototype and black-box boundary tests. Not a claim of biological realism or equivalence to Brian2/NEST.

### 2. Neural model grounding (LIF)

- **Claim:** LIF is a standard spiking neuron abstraction with membrane integration/leak, threshold spike, reset, and refractory period.
  - Source URL: https://brian2.readthedocs.io/en/2.9.0/user/models.html ; https://neuronaldynamics-exercises.readthedocs.io/en/latest/exercises/leaky-integrate-and-fire.html ; https://www.cns.nyu.edu/~eorhan/notes/lif-neuron.pdf
  - Documentation version/date: accessed 2026-12-11
  - Relevant platform: model/math
  - Verification status: VERIFIED_DOCUMENTATION (PDF partially verified by snippet/metadata)
  - Engineering implications: LIF is an acceptable initial model for synthetic dynamics. It must be described as an abstraction, not a human neuron equivalent.

### 3. LFP/EEG-like measurement realism limits

- **Claim:** Point-neuron networks do not directly produce EEG/LFP without spatial/morphological assumptions; proxy methods can approximate but are model-dependent.
  - Source URL: https://www.biorxiv.org/content/10.1101/2020.11.02.364802v1.full ; https://www.biorxiv.org/content/10.1101/2024.07.10.602833v1.full.pdf ; https://www.sciencedirect.com/science/article/abs/pii/S1053811909013299
  - Documentation version/date: 2020/2024 preprints and 2010 abstract (accessed 2026-12-11)
  - Relevant platform: computational neuroscience
  - Verification status: PARTIALLY_VERIFIED
  - Engineering implications: NeuroCore may expose "LFP-like" or "EEG-like" *synthetic proxy* modalities only with explicit limitations. No claim of equivalence to human EEG or neuron-level access from aggregate signals.

### 4. Storage / versioning / integrity

- **Claim:** SHA-256 hashes and JSON manifests are sufficient for basic dataset/config integrity checks in a local prototype.
  - Source URL: https://docs.python.org/3/library/hashlib.html ; https://docs.python.org/3/library/json.html
  - Documentation version/date: Python 3.11 stdlib docs (concept), local Python 3.11.2 runtime
  - Relevant platform: Python
  - Verification status: VERIFIED_BY_TEST
  - Engineering implications: Implemented `neurocore/storage/dataset_store.py` with SHA-256 payload hashes, manifest, export/import, and tamper detection test.

### 5. Local UI/API feasibility

- **Claim:** A local stdlib HTTP server + static HTML/JS UI can expose real simulator/experiment controls without external web dependencies.
  - Source URL: https://docs.python.org/3/library/http.server.html ; local implementation
  - Documentation version/date: Python 3.11 stdlib, local runtime
  - Relevant platform: Python
  - Verification status: VERIFIED_BY_TEST
  - Engineering implications: Used for NeuroCore UI/API (`neurocore/api/server.py`, `neurocore/ui/*`). This avoids Node/frontend build dependencies in the sandbox.

## What was not verified

- Brian2/NEST were not installed or benchmarked in this repo.
- No biological validation against real neural recordings.
- No EEG hardware integration.
- No large-scale performance benchmark.
- No proof that the implemented decoder generalizes across broad config families; only small synthetic smoke/automated tests exist.

## Key decision consequence

The prototype uses a custom NumPy LIF/ALIF simulator for transparency and testability in the current environment, while documenting Brian2/NEST as evidence-backed future/alternative engines. This is a scoped prototype decision, not a claim of best simulator.
