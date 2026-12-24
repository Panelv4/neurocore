# Neurocore Hackathon — Repository Audit (Phase 1)

**Date:** 2026-12-24
**Repository:** https://github.com/panelv4/neurocore
**Audited commit:** `44c4687b14d00e0d6122ff47acf2a61c14a708ce` (branch `arena/045475e8-neurocore`)
**Auditor role:** lead computational neuroscience researcher / ML engineer
**Purpose:** pre-hackathon scientific audit. No model or architecture changes were made in this phase.

---

## 0. TL;DR

- The repository contains **two prototypes**: **NSC** (EEG-style acquisition/processing, synthetic-only) and **Neurocore** (synthetic spiking simulator + independent decoders + experiment harness).
- **All results in the repository are synthetic.** There is **no real EEG data anywhere** in the repo (no `.edf/.bdf/.set/.csv` physiological data files, no dataset downloads). Any hackathon material must state this explicitly.
- The scientific core is **well instrumented and unusually honest** for a prototype: leakage guards, sealed blind labels, shuffled-label negative controls, held-out-config evaluation modes, and multiple published *negative* results (Phases 16–19).
- The main scientific risks are: (1) a **deterministic encoder shortcut** that inflates headline decoding numbers, (2) **stimulus-statistics confounds** (length/char-gain), (3) the **reward-modulated decoder is a hybrid** (reward update + supervised hint) evaluated with **test-time exploration** and **unmatched training budgets** versus supervised baselines, and (4) **reproducibility gaps** (Phases 18/19 runner scripts lived in `/tmp` and were never committed; NSC tests fail in a fresh environment).
- Recommended posture for the hackathon: **lead with controlled, seed-replicated, held-out comparisons and negative/limitation findings; do not lead with near-ceiling within-config accuracy.**

---

## 1. Repository structure and current implementation

### 1.1 Two coexisting prototypes

| Prototype | Path | What it is | Status |
|---|---|---|---|
| **NSC 0.1.0** | `nsc/`, `tests/`, `android/` | Offline-first EEG-style acquisition (BrainFlow synthetic board), filtering, PSD/band powers, features, experiment/session storage, CSV/JSON + BIDS-inspired export, small ML demo | Research prototype; verified only against **synthetic** signal sources |
| **Neurocore** | `neurocore/`, `tests_neurocore/`, `docs/neurocore/`, `artifacts/` | Black-box workflow: hidden LIF/ALIF spiking simulator → observation gateway (forbidden-field filtering) → independent decoders (incl. reward-modulated) → experiment controller with sealed blind labels, ablations, negative controls | Active research prototype; all signals simulated |

Supporting material: `web/phase13_dashboard/` (3D dashboard), `scripts/` (phase runners 10–15), `artifacts/` (phase 10–19 outputs), `docs/` (methodology/limitations gates).

### 1.2 Simulator (hidden side)

- `neurocore/simulator/engine.py`: custom NumPy **LIF/ALIF** networks (Euler, dt=1 ms), random sparse E/I connectivity with delays, Poisson-like background, per-trial noise/jitter, deterministic seeds.
- `LinguisticEncoder` (inside the simulator): maps a text stimulus to an input-current pattern with three encoding modes: `fixed_global` (legacy deterministic char→neuron index mapping), `run_randomized_shared`, `topology_randomized` (Phase 11 hardening).
- Optional **STDP plasticity** + homeostasis helper (Phase 16; default **disabled**).
- Phase 18/19 finding (negative, well documented): **no self-sustaining attractor regime found** in tested parameter ranges; STDP changes weights but **does not improve associative retrieval** vs no-plasticity and shuffled controls.

### 1.3 Observation gateway (decoder boundary)

- `neurocore/observation_gateway/gateway.py`: allow-list + deny-list (`FORBIDDEN_FIELDS` includes stimulus, labels, seeds, config, weights, connectivity, `mapping_seed`, `encoding_mode`) with a final runtime assertion. Modality profiles (`intracellular_sim`, `extracellular_sim`, `lfp_like`) further restrict measurements.
- Trial IDs are opaque SHA-256 hashes. Blind-test labels are sealed in a separate controller-only file (`neurocore/experiments/splits.py`).
- **Verdict: no code-level label leakage found in the observation path.** Tests assert this (`tests_neurocore/test_neurocore.py`, `test_validation_milestone.py`).

### 1.4 Decoders (models)

| Model | File | Type | Training |
|---|---|---|---|
| `RandomDecoder` | `decoder/baselines.py` | chance baseline | none |
| `MajorityDecoder` | `decoder/baselines.py` | prior baseline | train label counts |
| `RateCentroidDecoder` | `decoder/baselines.py` | simple supervised | centroids |
| `SoftmaxDecoder` | `decoder/temporal.py` | supervised linear (primary supervised baseline) | full-batch GD, 400–500 epochs |
| `MLPDecoder` | `decoder/classical.py` | supervised 1-hidden MLP | full-batch GD, 400 epochs |
| `ReservoirDecoder`, `TemporalConvDecoder`, `TemporalRNNDecoder` | `decoder/classical.py`, `decoder/temporal.py` | temporal baselines | **perform at/near chance** (see §3) |
| `RewardModulatedDecoder` | `decoder/reward.py` | decoder-side three-factor-style online rule | single online pass with `apply_feedback(correct_label, reward)` |

**Important property of the reward decoder (must be disclosed in any comparison):**

1. It contains a documented **hybrid supervised hint**: on a correct prediction with positive reward, an extra `0.2 ×` supervised gradient term is added (`reward.py`, `apply_feedback`). It is therefore *not* a pure reward-only learner.
2. It uses **epsilon-greedy exploration (ε=0.05) at prediction time**, including at evaluation time — test-time randomness that supervised baselines do not have.
3. In the standard runner it receives **one pass** over training data while supervised baselines receive **400–500 full-batch epochs** on the same data — **unmatched training budgets**.

### 1.5 Datasets

- **No stored datasets exist.** No `.edf/.bdf/.set/.npy/.parquet` physiological files; no CSVs except vendored numpy test data. Everything is generated on the fly:
  - Neurocore: simulator-generated observations from stimulus lists (e.g., `S0_original`, `S1_length_matched`, `S2_anagram_order` defined in `artifacts/phase12/STIMULUS_DESIGN.md`, sentence sets in Phase 14).
  - NSC: `nsc/ml/pipeline.generate_synthetic_labeled_windows()` (synthetic 2-class "low/high alpha" patterns, explicitly labeled *not mental states*).
- **Real EEG results: none.** BrainFlow was verified only with its **Synthetic Board**. README and docs state this consistently.

### 1.6 Metrics

Implemented in `neurocore/evaluation/metrics.py`: accuracy, macro-F1, per-class precision/recall/F1, confusion matrix, **percentile bootstrap 95% CIs** (trial-resampling; documented as approximate). The repo does **not** currently compute **balanced accuracy** explicitly (test sets are class-balanced by construction, so accuracy ≈ balanced accuracy there — but this must be verified per experiment, not assumed).

### 1.7 Experiments, phases and existing results (inventory)

| Phase | Artifact dir / script | Question | Headline result (as recorded) | Real EEG? |
|---|---|---|---|---|
| 10 | `artifacts/large_scale_validation/`, `scripts/run_phase10_validation.py` | Is stimulus info decodable? | Static decoders 0.92–0.99 held-out topology; temporal ≈ chance; shuffled-label control ≈ chance; **encoder shortcut flagged as major confound** | No (synthetic) |
| 11 | `artifacts/phase11/`, `scripts/run_phase11_validation.py` | Does decoding survive removal of the fixed encoder mapping? | `topology_randomized` collapses neuron-index held-out decoding (softmax 0.257 vs 0.10 chance); pop-invariant features retain partial signal (0.506 ± 0.079) | No |
| 12 | `artifacts/phase12/`, `scripts/run_phase12_validation.py` | Stimulus-statistics confounds (length/char-gain) | Input-statistics baselines identify stimuli at up to 1.0 accuracy; S1/S2 controlled sets introduced; cross-length confusion near zero | No |
| 13–15 | `artifacts/phase13_live/`, `scripts/run_phase13_live.py` … `run_phase15_boundary_live.py` | Sentence/boundary generalization | Pop-inv softmax ~0.51–0.73 under topology-randomized; neuron-index ~0.22–0.49; fixed_global reference ~0.92–0.99; shuffled controls ≈ chance | No |
| 16 | `artifacts/phase16/`, `tests_neurocore/test_phase16_stdp_memory.py` | STDP + associative memory harness | STDP implemented and test-verified; memory experiments executed (mixed/negative) | No |
| 17 | `artifacts/phase17/` | Cross-trial persistent-trace pairing | **Negative**: accuracy 0.111 on/off, weights changed, retrieval unchanged | No |
| 18 | `artifacts/phase18/` | Attractor regime / causal A/B/C associative memory | **Negative**: 288-config sweep → all quiet regimes; STDP A vs no-plasticity B vs shuffled C → **identical accuracy (0.100)** across 5 seeds | No |
| 19 | `artifacts/phase19/` | 88-experiment memory/dynamics campaign | 43 executed / 35 blocked / 10 pending; **negative core findings** (no attractor, no STDP retrieval advantage, pattern completion at/below chance) | No |

**Synthetic vs real EEG separation:** every row above is synthetic. NSC's "ML demo" is also synthetic. There are **zero** real-EEG results, and no claims of real-EEG validation should appear in hackathon material.

---

## 2. Unsupported or at-risk scientific claims

Ranked by risk. "Unsupported" = not (yet) backed by the evidence in this repository.

| # | Claim (as it may be read) | Evidence status | Where the risk comes from |
|---|---|---|---|
| C1 | "Neurocore decodes stimuli from neural activity at 92–99% on held-out topologies" | **Conditionally true, easily misread.** True only under `fixed_global`/`run_randomized_shared` encoding where a deterministic char→neuron-index signature exists (Phase 10/11/12 audits). Under `topology_randomized` held-out evaluation it falls to ~0.26 (neuron-index features) | Encoder shortcut; headline numbers quoted without encoding condition |
| C2 | "The decoder reads neural computation / emergent representations" | **Unsupported.** Much separability is attributable to trivial stimulus statistics (length → pulse count; char-gain; char identity). Input-stats baselines reach up to 1.0 (Phase 12) | Task design, not code leakage |
| C3 | "Reward-modulated learning is competitive with / superior to supervised learning" | **Not established.** Existing runs show reward ≈ 0.70–0.85 vs supervised ≈ 0.93–0.99 — i.e., consistently *behind* supervised, with hybrid-hint and budget asymmetries confounding interpretation (see §1.4) | No matched-budget, no reward-only ablation, no test-time-exploration control published |
| C4 | "Held-out-config evaluation proves generalization" | **Overstated.** Held-out config varies realization parameters but keeps network size and (usually) encoding scheme fixed; it is a *stronger synthetic check*, not cross-condition or real-world generalization | Docs are careful; UI/reports can still read as stronger than warranted |
| C5 | "Temporal dynamics add no information" | **Unsupported.** Temporal decoders (TCN/RNN/reservoir) sit at chance, but Phase 10 explicitly notes they may be underpowered/poorly featured. Absence of evidence ≠ evidence of absence | Implementation limitation confounded with scientific conclusion |
| C6 | "LFP/EEG-like proxies support EEG-facing claims" | **Unsupported for real EEG.** `lfp_proxy_mv` is a mean-membrane-potential proxy, explicitly documented as not a biophysical LFP/EEG model | Any phrasing that drops the word "synthetic/proxy" |
| C7 | "Reproduces across simulators / biologically validated" | **False as stated.** Brian2/NEST never integrated; no biological data | Must not appear in any submission text |
| C8 | Phase 14/15 "brain-testing parameters" (latency, SNR-like, band power) | **Framing risk.** These are synthetic-template parameters; the report itself adds a real-EEG mapping disclaimer, but tables can be screenshotted without it | Presentation risk |

**Claims that ARE supported (safe to lead with):**

- The observation gateway prevents label/seed/config leakage in the decoder input path (tests + audits).
- Shuffled-label controls center at chance across phases (100-rep means ≈ 0.09–0.10).
- Stimulus identity is linearly/centroid-separable in per-neuron rate features *under fixed encoder mappings*, and this **collapses** when mappings are randomized per topology (Phase 11) — an honest, replicated negative control.
- STDP changes weights but does **not** improve associative retrieval under the tested protocols (Phases 17–19, multi-seed, causal A/B/C controls) — a strong, defensible *negative* result.
- No self-sustaining attractor regime was found in a 288-configuration sweep (Phase 18).

---

## 3. Reproducibility problems

| # | Problem | Evidence | Impact |
|---|---|---|---|
| R1 | **Phase 18/19 runner scripts not in the repository.** Phase 19 report: "Runner helper: `/tmp/phase19_exec.py` (used during execution; not committed as product code)"; Phase 18 similar | `artifacts/phase19/PHASE19_FINAL_REPORT.md` §3 | ~130 experiment results cannot be re-executed from the repo alone |
| R2 | **Fresh-environment test failures.** `pytest tests` → **7 failed, 18 passed, 1 skipped** (BrainFlow not installed; `spectral_entropy` returns `None` in feature tests). `pytest tests_neurocore` → **39 passed** | executed 2026-12-24 at audited commit | README's "26 passed" claim reflects a previously provisioned environment, not a fresh clone; dependency set is under-specified (`pyproject.toml` lacks scipy/matplotlib/pytest extras wiring for `neurocore`) |
| R3 | **Undeclared runtime dependencies for Neurocore.** `pyproject.toml` packages only `nsc*`; `neurocore` is run via `PYTHONPATH=.` | `pyproject.toml` | New contributors can't `pip install -e .` and run neurocore |
| R4 | **Environment drift in verified-status notes.** README "What is verified" dates to 2026-12-11 with specific versions (BrainFlow 5.24.0) not pinned in a lockfile | `README.md` | Results depend on unpinned stack |
| R5 | **Bootstrap CIs resample trials, not independent units** (topologies/runs). Trials within a topology share a network realization → **pseudo-replication**; CIs are too narrow for cross-config claims | `metrics.py` docstring acknowledges approximation; still used as headline CIs | Overconfident uncertainty quantification |
| R6 | **Multiple comparisons without correction.** 100s of experiment cells across Phases 10–19; no family-wise/FDR control | artifacts | Inflated false-positive risk for any "positive" claim picked post hoc |
| R7 | **Split generation is per-script, not centralized.** Phase scripts each re-implement seeding/shuffling; `split_dataset()` warns it must not be used for cross-config claims but is the default path in several flows | `runner.py` | Risk of inconsistent splits between methods if scripts diverge |
| R8 | **UI/live dashboards store large JSON blobs in artifacts** (`PHASE15_BOUNDARY_FULL_RESULTS.json` contains plotted series); partial vs full result files coexist | `artifacts/phase13_live/` | Ambiguity about which file is canonical |

---

## 4. Experimental leakage & shortcut risks

**Code-level leakage (label/seed/config into decoder inputs): NOT FOUND.** Gateway allow/deny lists, opaque trial IDs, sealed blind labels, and runtime assertions are in place and tested.

**Design-level shortcuts (the real risk):**

| # | Shortcut | Mechanism | Status |
|---|---|---|---|
| S1 | **Deterministic encoder→neuron signature** (`fixed_global`) | `ord(ch)`-based char-index mapping gives each stimulus a stable per-neuron rate fingerprint, largely topology-invariant | Quantified in Phases 10–12; controlled via `topology_randomized` mode — **must be the default reporting condition for strong claims** |
| S2 | **Stimulus length → pulse count → total drive** | One current pulse per character; total injected current scales with length | Quantified Phase 12; mitigated by `S1_length_matched` stimulus set |
| S3 | **Char-gain / char-frequency statistics** | `char_gain = f(ord(ch))` deterministic; char-frequency baselines identify stimuli at 1.0 even on length-matched sets | Quantified Phase 12; **not fully removable** without encoder redesign (only S2-style order-controlled sets partially help) |
| S4 | **Reward decoder hybrid hint** | Supervised gradient term inside `apply_feedback` | Documented in code; **not separated in any published ablation** |
| S5 | **Test-time ε-greedy in reward decoder** | 5% random actions during evaluation | Not controlled in published results |
| S6 | **Unmatched training budgets** | reward: 1 pass; supervised: 400–500 epochs | Not controlled in published results |
| S7 | **Scaler fit scope** | Scalers fit on train only (checked) — OK; but `observe_for_scaling` uses *all* training observations before online learning (transductive use of unlabeled train inputs — acceptable, documented) | Low risk |
| S8 | **Within-config results quoted alongside held-out numbers** | Same-config test shares network realization with train | Docs warn; presentation risk remains |

---

## 5. Current baseline (documented BEFORE any changes)

Per the directive, the existing model was **not modified**. Baseline state at audited commit:

- **Tests:** `tests_neurocore` → 39/39 pass; `tests` (NSC) → 18 pass, 7 fail (missing BrainFlow + spectral dependency), 1 skip.
- **Existing headline numbers** (from artifacts, all synthetic): see table in §1.7. Key reference points for the hackathon comparison: reward-modulated ≈ 0.70–0.85 accuracy vs supervised softmax ≈ 0.93–0.99 under comparable conditions; near-chance temporal decoders; shuffled-label controls ≈ chance.
- **Reward implementation facts** to be preserved as-is for the documented baseline: `lr=0.01`, ε=0.05, hybrid hint weight 0.2, single online pass in the standard runner.

---

## 6. Prioritized list of improvements

### P0 — required before any hackathon submission (scientific validity)

1. **Report all decoding results conditioned on encoding mode + feature set**, and lead with the `topology_randomized` (shortcut-controlled) condition, not `fixed_global` ceilings. (Addresses C1/S1.)
2. **Run the controlled three-way comparison** (random vs supervised vs reward-modulated) with identical datasets/splits, multiple seeds, held-out evaluation, balanced accuracy + macro-F1, noise robustness, and reward ablations — see `EXPERIMENT_PROTOCOL.md`. (Addresses C3/S4/S5/S6.)
3. **State plainly in every deliverable: "all data are synthetic; no real EEG was used or validated."** Remove or rephrase any EEG-facing framing that could be screenshot without its disclaimer. (Addresses C6/C8.)
4. **Disclose the reward decoder's hybrid supervised hint and test-time exploration** next to any reward-vs-supervised number. (Addresses S4/S5.)

### P1 — high value, do if time permits

5. **Match training budgets** in the comparison (report reward learning curves vs feedback events; include a multi-pass reward probe) so the supervised-vs-reward gap is interpretable. (S6.)
6. **Move uncertainty estimation to the independent unit** (seed/topology-level bootstrap or hierarchical bootstrap) instead of trial-level CIs for cross-config claims. (R5.)
7. **Commit runnable scripts for every artifact directory** (Phase 18/19 `/tmp` runners), or mark those artifacts "results not re-executable from repo". (R1.)
8. **Fix fresh-clone test failures**: declare deps (`scipy`, `brainflow` optional-extras, `matplotlib`), package `neurocore` in `pyproject.toml`, and re-verify README test counts. (R2/R3/R4.)

### P2 — meaningful scientific upgrades

9. **Stimulus-set hardening**: adopt order-controlled sets (S2 anagrams / sentence order controls) as the primary task to neutralize char-statistics shortcuts (S2/S3).
10. **Add a second simulator backend** (Brian2 LIF) for one replication experiment — currently the single largest missing piece of external validity (C7).
11. **Temporal-decoder audit**: verify whether near-chance temporal results reflect information absence or implementation/feature limits before any claim about temporal information (C5).
12. **Multiple-comparison policy**: preregister the primary endpoint(s) for the hackathon experiment family and treat everything else as exploratory (R6).
13. **Balanced accuracy in `neurocore/evaluation/metrics.py`** as a first-class metric (currently implicit via balanced test sets).

### P3 — engineering/UX

14. Centralize split/seed generation in one module used by all scripts (R7); canonicalize partial vs full artifact files (R8).
15. Add a single `make hackathon` / `scripts/run_hackathon_comparison.py` entry point with pinned requirements and a results-hash manifest.

---

## 7. Audit conclusion

The repository is a **serious, self-critical synthetic-research prototype** with strong leakage hygiene and an unusually honest negative-results record. It is **not** a real-EEG validation effort and must not be presented as one. The scientifically defensible hackathon story is: *"a controlled, seed-replicated benchmark of reward-modulated vs supervised vs random decoding on a leakage-guarded synthetic spiking pipeline, with shortcut controls, noise robustness, and honest negative findings"* — provided the controlled comparison in `EXPERIMENT_PROTOCOL.md` is executed and reported as specified here.

---

## 8. Phase-5 integrity audit (2026-12-24, final submission phase)

Scope: the two new experiments (label-shuffle replication, feedback-limited), the new
deliverables, and the submission as a whole. Original experiment outputs re-verified as
untouched.

| # | Check | Method | Result |
|---|---|---|---|
| I1 | Original artifacts unmodified | `git status` — no tracked file modified; only new untracked files added | **PASS** — `artifacts/hackathon/*.csv`, manifests, fig1–5, protocols, results all byte-identical to `cbe24a8` |
| I2 | Unseeded randomness in runners | grep for `np.random.*` without `default_rng`/seed in `scripts/*.py` | **PASS** — none found |
| I3 | Test-label access during training | review of both new runners: `te_y` used only inside `evaluate_predictions` / post-hoc purity | **PASS** |
| I4 | Determinism of new experiments | feedback-limited: two independent quick runs → metrics bit-identical (96/96 rows); label-shuffle: in-run double execution of seed 11/A → identical | **PASS** |
| I5 | SHA-256 manifests | recomputed all hashes in all 3 manifests (main, label-shuffle, feedback-limited) | **PASS** — 21/21 files match |
| I6 | Unit tests | `pytest tests_neurocore -o addopts=` | **PASS** — 39/39 |
| I7 | Missing dependency pinning | new `requirements.txt` (numpy, scipy, matplotlib, pandas, pytest, python-pptx) | **FIXED** (audit R2 partially addressed; NSC `tests/` still need optional BrainFlow — documented, not chased) |
| I8 | Untracked scripts | `run_label_shuffle_replication.py`, `run_feedback_limited.py`, `build_hackathon_presentation.py` | **FIXED** — committed in this phase |
| I9 | Ambiguous artifact names | new outputs in dedicated subdirs (`label_shuffle_replication/`, `feedback_limited/`) with own manifests | **PASS** |
| I10 | CI correctness / multiplicity | inference on seed-level paired bootstrap; trial-level CIs labeled approximate; each new experiment preregisters its own contrast family; all contrasts published | **PASS with documented caveats** (R5/R6 remain for the original frozen experiment, unchanged by design) |
| I11 | Numbers cited in docs vs artifacts | spot-verified headline numbers in `JUDGES_QA.md`, `SUBMISSION_README.md` against the CSVs (corrected 3 citation errors pre-commit) | **PASS** |
| I12 | Analysis-code bug found & disclosed | Monte-Carlo null in label-shuffle runner double-counted impure credit (null ≈0.13 instead of 0.10); corrected model, nulls regenerated from saved raw data via `--reanalyze`, raw outputs untouched, disclosure in `replication_config.json` and `LABEL_SHUFFLE_ANALYSIS.md` §2 | **FIXED & DISCLOSED** |
| I13 | Fresh-clone reproduction | `git clone --branch arena/045475e8-neurocore` at `7da55ca` → venv → `pip install -r requirements.txt` → `pytest tests_neurocore` → full `run_hackathon_comparison.py` → both new runners `--quick` → deck build | **PASS** — 39/39 tests; main run exit 0; fresh `hackathon_results_long/summary/paired_contrasts.csv` **SHA-256 byte-identical** to committed artifacts; fresh manifest 6/6 self-check; label-shuffle & feedback-limited quick runs exit 0; deck builds (14 slides) |
| I14 | Deck uses real plots only | `scripts/build_hackathon_presentation.py` embeds only committed PNGs from `artifacts/**/plots/`; disclaimer verbatim on all 14 slides (programmatically verified) | **PASS** |

Conclusion: no issue materially undermining the submission remains open; negative results
(shortcut, chance-level held-out cells, insensitive noise test, lost contest, resolved
anomaly) are preserved as required.
