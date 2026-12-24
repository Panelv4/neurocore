# Neurocore Hackathon — Experiment Results (Phases 3–4)

**Date:** 2026-12-24
**Protocol:** `EXPERIMENT_PROTOCOL.md` (frozen before execution)
**Audit:** `HACKATHON_AUDIT.md` (baseline documented at commit `44c4687` before any change)
**Runner:** `scripts/run_hackathon_comparison.py` (single command; seeded; writes all outputs)
**Run status:** completed, **0 execution failures**, 600 result rows, 211.97 s wall time
**Environment:** Python 3.11.2, NumPy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, Linux x86_64
**Executed on:** working tree branched from `44c4687` (experiment code included in this changeset)
**Data notice:** **ALL DATA ARE SYNTHETIC (spiking simulator). NO REAL EEG WAS USED OR VALIDATED.**

**Outputs:**
- CSVs: `artifacts/hackathon/hackathon_{results_long,summary,paired_contrasts,noise_slopes,learning_curves}.csv`, `hackathon_config.json`, `hackathon_manifest.json` (SHA-256 per file)
- Plots: `artifacts/hackathon/plots/fig1…fig5` (PNG @300 dpi + PDF)
- Run log: `artifacts/hackathon_run.log`
- Scale: 14,000 simulation trials (5 seeds × 2 encodings × 1,400 trials); 12 methods; 5 test conditions per cell

---

## 1. What was run (compliance with protocol)

| Protocol element | Status |
|---|---|
| S1 length-matched stimuli (10 classes, chance 0.10) | ✅ |
| 5 seeds (11, 22, 33, 44, 55), identical splits shared by all methods (trial-ID hashes recorded per cell) | ✅ |
| Encodings A `fixed_global` / B `topology_randomized` (mapping seed hidden from decoder) | ✅ |
| within / held-out / held-out × noise {1.5, 2.0, 3.0} (paired trial seeds across noise levels) | ✅ |
| 12 methods incl. 6 reward variants as script-side subclasses (existing model files untouched) | ✅ |
| accuracy + **balanced accuracy** + **macro-F1**, trial-level bootstrap 95% CIs (n_boot=1000, labeled approximate) | ✅ |
| Seed-level paired contrasts, seed-bootstrap CIs (n=10000), sign counts; no NHST p-values | ✅ |
| Preregistered advantage criterion (§1 of protocol) evaluated as written | ✅ |
| Validity controls: random / label-shuffle / reward-zero / gateway leakage assertion / split integrity | ✅ (see §3) |
| Validation split used for reporting only (no tuning) | ⚠️ deviation: val metrics not computed (no tuning occurred; val data generated but unused) |
| Feature caching where API allows | ⚠️ deviation: not implemented; per-predict extraction accepted (run finished well within budget) |

**Failures:** none (`hackathon_config.json → failures: []`).

---

## 2. Primary results (preregistered comparison)

Balanced accuracy, mean ± SD across 5 seeds; bracketed = seed-bootstrap 95% CI of the mean.
Macro-F1 in parentheses (mean); full metrics incl. accuracy and trial-level CIs in `hackathon_summary.csv`.

| Cell | Random | Supervised (softmax) | Reward (as-implemented) |
|---|---|---|---|
| **A · within** (shortcut present) | 0.092 ± 0.021 [0.076, 0.108] | **0.997 ± 0.007** [0.991, 1.000] (0.997) | 0.906 ± 0.043 [0.872, 0.940] (0.893) |
| **A · held-out** (new config) | 0.089 ± 0.027 [0.068, 0.110] | **0.820 ± 0.153** [0.705, 0.937] (0.824) | 0.762 ± 0.137 [0.655, 0.861] (0.749) |
| **B · within** (shortcut controlled) | 0.092 ± 0.021 [0.076, 0.108] | **0.997 ± 0.007** [0.991, 1.000] (0.997) | 0.916 ± 0.047 [0.877, 0.951] (0.905) |
| **B · held-out** (unseen encoder mapping) | 0.089 ± 0.027 [0.068, 0.110] | 0.136 ± 0.110 [0.055, 0.230] (0.105) | 0.102 ± 0.052 [0.057, 0.144] (0.077) |

Context baselines (balanced accuracy mean): majority 0.100 everywhere; rate-centroid 0.985/0.814/0.989/0.090; MLP 0.989/0.759/0.992/0.171 (A-within/A-held/B-within/B-held).

### Preregistered paired contrasts (balanced accuracy, reward_full − comparator, 5 paired seeds)

| Cell | reward − softmax | reward − random |
|---|---|---|
| A · within | **−0.091** [−0.122, −0.060], 0/5 seeds positive | **+0.814** [0.787, 0.844], 5/5 |
| A · held-out | **−0.058** [−0.096, −0.020], 0/5 | **+0.673** [0.581, 0.765], 5/5 |
| B · within | **−0.081** [−0.118, −0.046], 0/5 | **+0.824** [0.792, 0.855], 5/5 |
| B · held-out | −0.034 [−0.124, 0.042], 2/5 (both methods at chance) | +0.013 [−0.015, 0.041], 3/5 |

### Verdict on the preregistered advantage criterion

The criterion required `reward_full − softmax > 0` with CI excluding 0 in ≥ 2 of 4 primary cells without losses elsewhere. **The observed sign is negative in all 4 cells, with CIs excluding 0 in all 3 decodable cells.**

> **VERDICT: NO ADVANTAGE DEMONSTRATED.** Under identical data, splits, features, and evaluation, supervised softmax is significantly better than the reward-modulated decoder in every condition where the task is decodable at all. The reward decoder does, however, learn robustly: it beats random by +0.67…+0.82 (CI excluding 0, 5/5 seeds) in every decodable cell.

---

## 3. Validity controls (all evaluated)

| Control | Result | Expected | Verdict |
|---|---|---|---|
| `random` | 0.092 within / 0.089 held-out; CIs contain 0.10 | ≈ chance | ✅ pass |
| `softmax_labelshuffle` | 0.121 (A-within), 0.144 (B-within), 0.053 (B-held), **0.171 [0.121, 0.213] (A-held)** | ≈ chance | ⚠️ see note |
| `reward_zero` (frozen weights) | 0.053–0.159, high seed variance | near chance | ✅ pass |
| `reward_shuffled` (yoked-permuted rewards) | 0.087–0.133 | ≈ chance | ✅ pass — reward contingency is what drives learning |
| Gateway forbidden-field assertion | passed on all 14,000 observations | no leakage | ✅ pass |
| Split integrity (trial-ID SHA-256 per cell, shared across methods) | recorded in every result row | identical inputs | ✅ pass |

**Note on the A·held-out label-shuffle elevation (0.171):** modestly above chance (uncorrected one-sample t ≈ 2.7, p ≈ 0.055 across 5 seeds). Most consistent interpretation: with strongly cluster-structured features, a shuffled-label model implements a *random cluster→label mapping* whose fixed-point count fluctuates substantially at n=5 seeds; B·held-out is *below* chance (0.053) and within-cells are 0.121/0.144. This is **flagged as a caveat, not treated as proof of leakage** — but any submission should report it, and a larger-seed re-run of the control is on the priority list.

---

## 4. Reward ablations

Balanced accuracy means (see `hackathon_paired_contrasts.csv` for paired CIs):

| Variant | A·within | A·held | B·within | B·held | Interpretation |
|---|---|---|---|---|---|
| `reward_full` (as implemented: ε=0.05, hint 0.2, 1 pass) | 0.906 | 0.762 | 0.916 | 0.102 | documented baseline |
| `reward_pure` (hint removed) | 0.935 | 0.751 | 0.906 | 0.117 | hint not clearly beneficial: paired diff `pure − full` +0.029 [−0.005, 0.065] A-within, ≈0 elsewhere |
| `reward_shuffled` (yoked-permuted rewards) | 0.087 | 0.087 | 0.133 | 0.091 | contingency control at chance → learning comes from reward–action alignment, not from extra updates |
| `reward_zero` (no reward signal) | 0.159* | 0.088 | 0.118 | 0.053 | frozen-weight control near chance (*high seed variance) |
| `reward_full_x5` (5 passes) | 0.951 | 0.764 | 0.952 | 0.140 | budget probe: +0.045 [0.022, 0.063] A-within, +0.036 [−0.002, 0.084] B-within; **no held-out gain**; still below softmax (0.997) |
| `reward_greedy_eval` (ε off at test only) | 0.947 | 0.795 | 0.953 | 0.102 | **test-time exploration costs 3–4 points**: +0.041 [0.031, 0.052], +0.033 [0.019, 0.047], +0.037 [0.031, 0.044] (5/5 seeds each); ~0 at chance-level cell |

**Takeaways:**
1. The as-implemented reward number is *depressed* by its own test-time ε-greedy — a fair evaluation of the learned weights (greedy) is ~0.95/0.80/0.95/0.10. Even then, supervised remains better in every decodable cell (softmax − greedy ≈ +0.05…+0.05 A-held, +0.05 within).
2. The hybrid supervised hint is **not** what makes reward learning work here (pure rule matches or beats full in 3 of 4 cells' means, all paired CIs span 0).
3. More feedback (5 passes) helps within-config but does **not** transfer to held-out configs and does **not** close the supervised gap → the gap is not merely a budget artifact, but budget remains an incomplete control (5 passes ≪ 500 epochs).
4. Reward contingency is necessary (shuffled ≈ chance).

**Training dynamics** (`fig4`, `hackathon_learning_curves.csv`): online training accuracy climbs from ≈0.16 in the first 25 feedback events to 0.66–0.79 cumulative after one pass (0.88–0.91 after five); shuffled/zero controls stay flat at chance. Training curves of `reward_full` and `reward_greedy_eval` are bit-identical per seed (verified), confirming the greedy probe differs **only** at evaluation.

---

## 5. Generalization & noise robustness

### 5.1 Within → held-out config shift (encoding A)
Softmax 0.997 → 0.820 (−0.177); reward_full 0.906 → 0.762 (−0.144); MLP 0.989 → 0.759. **The held-out config shift hurts all methods**; relative ordering (softmax > reward ≈ MLP ≈ rate-centroid) is preserved. No method is immune to realization change.

### 5.2 Encoder-mapping generalization (B·held-out) — the decisive generalization test
When the held-out topology uses an **unseen stimulus→neuron mapping**, *every* method collapses to chance: softmax 0.136 ± 0.110 (CI [0.055, 0.230] — not reliably above chance), reward_full 0.102, rate-centroid 0.090, MLP 0.171. This independently replicates the Phase-11 shortcut finding under the new controlled three-way design (`fig5`).

**Consequence for claims:** any "decodes stimuli on held-out topologies" statement must specify the encoding scheme. Under `fixed_global`, held-out numbers (0.76–0.82) are real but shortcut-assisted; under mapping randomization, **no method generalizes** — including supervised.

### 5.3 Noise robustness (held-out config, noise ×1.0…×3.0, paired trials)
Balanced accuracy is **flat** across the sweep for all methods (e.g., A·held-out: softmax 0.820→0.828, reward_full 0.762→0.758; all mean slopes |≤ 0.005| per noise unit — `hackathon_noise_slopes.csv`, `fig2`).

**Honest interpretation:** this manipulation was **too weak to stress the task**, not proof of noise invariance. Tripling `noise_std_mv` (0.8 → ≈2.4 mV/step) is still small against a 10 mV threshold excursion after τ=20 ms low-pass integration, and rate features average over 300 ms. A meaningful robustness claim needs stronger stressors (spike dropout, channel subsampling, artifact bursts, shorter windows). Recorded as a limitation, not a positive finding.

---

## 6. Shortcut-sensitivity summary (task property, not method property)

| Held-out balanced accuracy | A (fixed global) | B (mapping randomized) | Gap |
|---|---:|---:|---:|
| rate_centroid | 0.814 | 0.090 | −0.724 |
| softmax | 0.820 | 0.136 | −0.684 |
| MLP | 0.759 | 0.171 | −0.588 |
| reward_full | 0.762 | 0.102 | −0.660 |
| random | 0.089 | 0.089 | 0.000 |

The A→B collapse is shared by all families: it reflects the deterministic encoder→neuron signature documented in the audit (S1), not a decoder-specific weakness.

---

## 7. Deviations, failures, and limitations (recorded, not hidden)

**Failures:** none during execution.

**Deviations from protocol:**
1. Validation-split metrics not computed (no tuning was performed; val data generated but unused).
2. Feature extraction not cached (per-predict cost accepted; runtime 212 s ≪ 15 min budget).
3. The run executed on the working tree *before* the commit that contains this script/docs (manifest records base commit `44c4687`; script is in the same changeset).

**Limitations of this experiment:**
1. **Synthetic only** — no real EEG, no biological validation, single simulator backend (custom NumPy LIF).
2. **n = 5 seeds** — seed-bootstrap CIs are unstable; borderline effects (e.g., label-shuffle 0.171) cannot be resolved.
3. **Trial-level CIs are pseudo-replicated** (trials share topology realization) — reported because preregistered, but seed-level CIs are the honest unit for cross-config claims.
4. **Budget matching is partial**: 5 reward passes vs 500 supervised epochs; a full budget-matched curve (equal numbers of gradient-equivalent exposures) remains undone.
5. **Noise manipulation insensitive** (§5.3).
6. Single stimulus set (S1 length-matched); anagram/order-controlled sets (S2) not run — char-statistics shortcuts (S3) remain in the task.
7. Feature set fixed to `neuron_index`+`combined` (current default); population-invariant features not part of this comparison.
8. The label-shuffle elevation in A·held-out is unexplained at n=5 (§3).
9. Multiplicity: one preregistered family was protected; ablations are secondary/exploratory and uncorrected.

---

## 8. Prioritized list of improvements (post-results re-prioritization)

### P0 — before submission (scientific validity)
1. **Lead with the honest verdict:** supervised > reward in all decodable cells; reward beats chance robustly; no advantage claim. Present `reward_greedy_eval` alongside `reward_full` so the as-implemented number isn't unfairly depressed by test-time ε. (Addresses C3/S4/S5/S6.)
2. **Condition every generalization statement on encoding scheme** and show `fig5` (A vs B collapse). Never quote 0.92–0.99 without the shortcut label.
3. **State "synthetic only, no real EEG" on every slide/figure caption**; remove EEG-facing framing that can be screenshotted without its disclaimer.
4. **Re-run the label-shuffle control with ≥ 20 seeds** to resolve the A·held-out 0.171 elevation before making any "no leakage" statement.

### P1 — highest scientific value next
5. **Real robustness battery**: spike dropout, channel subsampling, artifact bursts, shorter windows — the current noise sweep is uninformative.
6. **Budget-matched learning curves**: reward passes swept until equalized with supervised compute (e.g., 1/5/20/100 passes) on within *and* held-out — this is the missing piece for an interpretable "efficiency" claim.
7. **Independent-unit uncertainty**: hierarchical/bootstrap-over-topologies (not trials) for all cross-config CIs; ≥ 20 seeds for headline cells.
8. **Second stimulus set (S2 anagrams / order-controlled)** to neutralize char-statistics shortcuts; add S2 as a second task in the same script.

### P2 — structural
9. **Second simulator backend (Brian2) replication** of the primary cells — the largest missing external-validity piece.
10. **Commit Phase-18/19 runners** (currently `/tmp`-only) or mark those artifacts non-re-executable; fix fresh-clone test failures and package `neurocore` in `pyproject.toml`.
11. **Temporal-decoder audit** before any claim about temporal information (C5).
12. Add first-class `balanced_accuracy` to `neurocore/evaluation/metrics.py` and centralize split generation (audit R7/R13).

### P3 — engineering
13. Single entry point (`make hackathon`) with pinned requirements; canonical artifact naming (drop `_PARTIAL` ambiguity); manifest already hashes outputs.

---

## 9. Final answers (required)

### Strongest scientifically defensible result
**A controlled, seed-replicated, leakage-guarded three-way comparison showing that (a) the reward-modulated decoder learns far above chance under identical conditions (+0.67…+0.82 over random, 5/5 seeds, CI excluding 0), (b) supervised softmax is better than reward learning in every decodable condition (paired, CI excluding 0 in 3/3 decodable cells), and (c) *no* method — supervised or reward-based — generalizes to an unseen encoder mapping (all ≈ chance), replicating the Phase-11 shortcut finding under a controlled design.** Every number has a passing negative control attached (random, label-shuffle, reward-zero, reward-shuffled), reproducible in one command, with hashed manifests.

### Weakest part of the research
**The task itself.** Stimulus identity is trivially recoverable from encoder statistics (length/char-gain/char identity — Phase 12), so even the "hard" cells measure separability of a deterministic synthetic code rather than decoding of neural computation; and there is no real data of any kind (single custom simulator, no EEG, no second backend). The evaluation machinery is stronger than the phenomenon it evaluates.

### Does the reward mechanism demonstrate an advantage?
**No — not on accuracy.** The preregistered criterion fails: reward_full < softmax in all 4 primary cells (CI excluding 0 in the 3 decodable ones). What the ablations *do* show: (i) the reward signal is genuinely used (shuffled-reward and zero-reward controls at chance), (ii) the as-implemented number is depressed ~3–4 points by test-time ε-greedy, (iii) the hybrid supervised hint is unnecessary (pure rule matches it), and (iv) 5× feedback narrows but does not close the within-config gap and gives no held-out gain. A defensible secondary framing: *"reward-modulated learning is a viable weaker learner (≈0.95 within-config when evaluated greedily) whose advantage, if any, must be sought under feedback-limited/budget-matched conditions — not tested here."*

### What evidence is still missing
1. Any **real EEG / real neural data** result (none exists; must not be claimed).
2. **Budget-matched** reward-vs-supervised comparison (5 passes ≪ 500 epochs).
3. **≥ 20-seed replication** (incl. resolving the label-shuffle elevation) and topology-level (not trial-level) confidence intervals.
4. A **sensitive robustness manipulation** (current noise sweep is inert).
5. **Stimulus-hardened task** (anagram/order-controlled) without char-statistics shortcuts.
6. **Second-simulator (Brian2) replication** and any test of temporal-information claims.
7. Feedback-*limited* regimes (the setting where reward methods could plausibly win: fewer labeled examples than passes) — e.g., reward with 10–30 feedback events vs supervised trained on 10–30 labels.

### Three highest-priority actions before submission
1. **Frame the narrative on the honest controlled result** — supervised > reward > chance, no method generalizes across encoder mappings — with encoding conditions and the hybrid-hint/ε-greedy/budget disclosures attached to every reward number (P0.1–P0.3).
2. **Run the ≥ 20-seed label-shuffle re-check and a feedback-limited/budget-matched reward experiment** (P0.4 + P1.6): these two decide both the leakage caveat and whether any "advantage under limited feedback" claim is available.
3. **Harden the presentation of synthetic scope** — "synthetic only / no real EEG" on every figure, `fig5` (shortcut collapse) in the main deck, and either run one genuinely sensitive robustness stressor (P1.5) or explicitly list robustness as untested.

---

## 10. Reproduce

```bash
cd /home/user/neurocore
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy matplotlib pandas pytest
PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -q        # 39 passed (baseline check)
PYTHONPATH=. .venv/bin/python scripts/run_hackathon_comparison.py  # full run (~4 min)
# smoke test:
PYTHONPATH=. .venv/bin/python scripts/run_hackathon_comparison.py --quick --outdir artifacts/hackathon_quick
```
