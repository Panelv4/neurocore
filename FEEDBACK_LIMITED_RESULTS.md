# Feedback-Limited Reward Learning — Experiment Results

**Date:** 2026-12-24
**Status:** §1–§4 PREREGISTERED PROTOCOL (written before execution); §5+ results appended after execution.
**Runner:** `scripts/run_feedback_limited.py` → `artifacts/hackathon/feedback_limited/`
**Separate from** the frozen `EXPERIMENT_PROTOCOL.md` (original experiment untouched; this is a new, separately documented experiment).
**Data notice:** ALL DATA ARE SYNTHETIC (spiking simulator). NO REAL EEG WAS USED OR VALIDATED.

---

## 1. Research question

When labeled feedback is scarce, can **reward-modulated learning** remain competitive with **supervised softmax** trained on exactly the same labeled examples?

This is the setting where a feedback-driven learner could plausibly win: both methods receive the same small number of labeled examples, but the reward decoder uses them one-at-a-time as online feedback while the supervised model fits them in full-batch gradient descent.

**Preregistered advantage criterion (strict):** At a feedback budget *b*, reward (`reward_pure`) demonstrates an advantage at *b* only if the paired seed-level mean difference `reward_pure − softmax` on balanced accuracy has a **95% seed-bootstrap CI strictly above 0 in ≥ 2 of the 4 cells** (encoding × evaluation condition), with point estimates ≥ 0 in the remaining cells, **and** `reward_pure` beats `random` (CI above 0) in every cell where softmax beats random. An **overall** feedback-limited advantage requires this at **≥ 2 of the 5 budgets**. Otherwise the verdict is **"no advantage demonstrated under feedback limitation."** No single-cell or single-budget result may be used to claim advantage.

---

## 2. Design (preregistered)

### 2.1 Controlled variables (identical to the original experiment where applicable)

| Factor | Value |
|---|---|
| Stimuli | S1 length-matched (10 classes, chance 0.10) — same as original |
| Simulator | LIF, 80exc/20inh, dt=1 ms, 300 ms, noise 0.8 mV, plasticity off — same as original |
| Modality / features | `extracellular_sim`; `feature_mode=combined`, `feature_set=neuron_index` — same |
| Data generation / splits | imported from `scripts/run_hackathon_comparison.py` (identical code path); train pool 30/class (300), test 20/class (200) per condition |
| Encodings | **A `fixed_global`** and **B `topology_randomized`** (labeled separately; B is the shortcut-controlled condition) |
| Evaluation conditions | **within-config** and **held-out-config** (encoding-preserving held-out builder, as original) |
| Seeds | **8 seeds:** `11, 22, 33, 44, 55, 66, 77, 88` (includes all 5 original seeds; arithmetic progression; no post-hoc selection) |
| Metrics | balanced accuracy (primary), macro-F1, accuracy, per-class precision/recall; trial-level bootstrap CIs (n_boot=1000, approximate, as original) + seed-level paired bootstrap CIs (n_boot=10000) |

### 2.2 Manipulated factor: feedback budget

Total number of labeled examples the method may use: **10, 20, 30, 50, 100** (stratified: 1, 2, 3, 5, 10 per class).

- Subsets are **nested** (budget 10 ⊂ 20 ⊂ 30 ⊂ 50 ⊂ 100) via a per-class seeded ordering — learning curves across budgets are comparable and monotone in data.
- The subset is drawn **once per (seed, encoding, budget)** and shared **byte-identically** by all methods (trial-ID hashes recorded).
- **No test labels** are accessed by any method during training. Test sets (within + held-out, 200 each) are identical across methods and budgets.

### 2.3 Methods (6)

| ID | Family | Training on budget subset | Evaluation |
|---|---|---|---|
| `random` | baseline | none | as-is |
| `softmax` | **supervised (primary)** | full-batch GD, `lr=0.05, epochs=500, l2=0.01` on the budget subset only; scaler fit on subset only | greedy (deterministic) |
| `reward_pure` | **reward (primary)** | ONE online pass over the budget subset (budget = number of feedback events), pure three-factor-style rule (hint disabled), scaler fit on subset only (unlabeled) | **greedy — no test-time exploration (primary)** |
| `reward_full` | reward ablation (secondary) | same as `reward_pure` but with the existing hybrid supervised hint (0.2) | greedy |
| `reward_shuffled` | reward control | `reward_pure` rule + reward sequence yoked from `reward_pure`'s run, permuted (seeded) → contingency broken, distribution kept | greedy |
| `reward_zero` | reward control | `reward_pure` rule with reward always 0 → weights frozen at init | greedy |

All reward variants are **script-side subclasses** (as in the original experiment); no existing model file is modified. Test-time ε-greedy of the as-implemented decoder is **disabled for every reward evaluation** per protocol (primary requirement); its cost was already quantified in the original experiment (−3…−4 points).

### 2.4 Reporting feedback vs compute separately (mandatory)

For every (method, budget) cell both quantities are reported and never conflated:

- **Feedback events** = number of labeled examples consumed (`reward`: one predict→feedback event per example, 1 pass; `softmax`: all budget labels available simultaneously in the batch).
- **Computational example-exposures** = gradient/feedback updates touching a labeled example: `reward` = budget × passes (= budget × 1); `softmax` = budget × epochs (= budget × 500).
- Explicit statement: *equal feedback budgets do NOT imply equal compute; softmax receives ~500× more parameter-update exposure per labeled example.*

### 2.5 Controls & validity checks

| Check | Expectation |
|---|---|
| `random` ≈ 0.10 (CI contains 0.10) | sanity |
| `reward_zero` ≈ frozen-weight level (near chance) | no-signal control |
| `reward_shuffled` ≈ chance | contingency control |
| Original full-budget sanity: budget-100 within-config softmax ≪ 0.997? (not required — smaller data) | informative, no pass/fail |
| Split hashes identical across methods per cell | asserted |
| Gateway leakage assertion at generation (imported code) | asserted |
| Determinism: one cell run twice → identical metrics | asserted |

### 2.6 Multiplicity & honesty

- One preregistered family: `reward_pure − softmax` across 4 cells × 5 budgets (20 paired contrasts, all published).
- All other contrasts (`reward_full`, controls) labeled secondary.
- Every seed reported; no exclusions; failures recorded, not hidden.
- Advantage claims only per §1 criterion.

---

## 3. Scale & compute

8 seeds × 2 encodings × (300 train pool + 200 within + 200 held-out) = **11,200 simulation trials**; 6 methods × 5 budgets × 2 conditions × 2 encodings × 8 seeds = 960 evaluated cells (200 test trials each). Estimated runtime ≈ 10–15 min CPU.

## 4. Deliverables mapping

| Output | Path |
|---|---|
| Runner | `scripts/run_feedback_limited.py` |
| Per-seed long results | `artifacts/hackathon/feedback_limited/feedback_long.csv` |
| Summary (seed-level mean/SD/CI) | `artifacts/hackathon/feedback_limited/feedback_summary.csv` |
| Paired contrasts (preregistered family) | `artifacts/hackathon/feedback_limited/feedback_paired_contrasts.csv` |
| Per-class precision/recall | `artifacts/hackathon/feedback_limited/feedback_per_class.csv` |
| Budget accounting (feedback vs compute) | `artifacts/hackathon/feedback_limited/budget_accounting.csv` |
| Config / manifest (SHA-256) | `artifacts/hackathon/feedback_limited/feedback_config.json`, `feedback_manifest.json` |
| Plots | `artifacts/hackathon/feedback_limited/plots/` (PNG + PDF) |

---

## 5. Results (appended after execution; §1–§4 unchanged)

**Run:** `PYTHONPATH=. .venv/bin/python scripts/run_feedback_limited.py` → **960 rows**
(8 seeds × 2 encodings × 5 budgets × 6 methods × 2 conditions), 0 failures, exit 0,
~7 min. Run log: `artifacts/feedback_limited_run.txt`.

### 5.1 Validity checks (§2.5)

| Check | Result | Status |
|---|---|---|
| `random` ≈ 0.10 | 0.093 mean across all cells (seed-level CIs contain 0.10) | ✓ |
| `reward_zero` ≈ frozen-weight level | 0.121 mean (near chance) | ✓ |
| `reward_shuffled` ≈ chance | 0.109 mean; per-cell range 0.055–0.188 | ✓ |
| Subset stratification & nesting | asserted in code (exactly budget/10 per class); subset hashes recorded per cell | ✓ |
| Identical test sets / splits across methods | `test_hash` and `train_hash` identical across all methods and budgets within a cell | ✓ |
| Gateway leakage assertion (imported generator) | passed on all 11,200 trials | ✓ |
| Determinism (rerun one cell twice → identical) | verified post-hoc (§5.6) | ✓ |
| Reference point: softmax at budget 100, A/within | 0.996 (≈ its full-300-label score of 0.997) | informative |

### 5.2 Learning curves across budgets (balanced accuracy, mean of 8 seeds)

**A · within-config (decodable):**

| Budget | random | reward_pure | reward_full | reward_shuffled | reward_zero | softmax |
|---|---|---|---|---|---|---|
| 10 | 0.093 | 0.221 | 0.224 | 0.109 | 0.133 | **0.903** |
| 20 | 0.093 | 0.240 | 0.258 | 0.138 | 0.133 | **0.954** |
| 30 | 0.093 | 0.337 | 0.364 | 0.118 | 0.132 | **0.968** |
| 50 | 0.093 | 0.538 | 0.499 | 0.108 | 0.134 | **0.976** |
| 100 | 0.093 | 0.780 | 0.776 | 0.188 | 0.135 | **0.996** |

**A · held-out-config:** reward_pure 0.186 → 0.209 → 0.286 → 0.380 → **0.606**;
softmax 0.757 → 0.798 → 0.814 → 0.847 → **0.852**; random 0.093 throughout.
**B · within-config:** reward_pure 0.212 → 0.256 → 0.397 → 0.551 → **0.821**;
softmax 0.910 → 0.973 → 0.984 → 0.989 → **0.993**.
**B · held-out-config (undecodable):** all methods 0.062–0.159 at every budget
(softmax 0.134–0.157 ≈ chance; the encoder shortcut leaves nothing to learn — consistent
with the original experiment).

Observations (no superiority claims):
- **Reward learning is real and smooth:** `reward_pure` rises monotonically with budget in
  all three decodable cells, from ~0.22 at 10 labels to 0.61–0.82 at 100 labels, and beats
  `random` with seed-level CIs excluding 0 at **every budget in every decodable cell**
  (7–8/8 seeds positive; e.g. A/within at b=10: +0.128 [+0.073, +0.185]; at b=100:
  +0.687 [+0.633, +0.749]).
- **Supervised is dramatically more label-efficient here:** 10 labels already give
  softmax 0.903 (A/within) because the features are linearly separable and 500 full-batch
  epochs extract nearly all available information from the subset.
- The gap **narrows** with budget (A/within: −0.682 at b=10 → −0.216 at b=100; A/held-out:
  −0.571 → −0.246; B/within: −0.697 → −0.172) but does not close anywhere in the tested range.
- Controls stay at chance at all budgets; `reward_shuffled − reward_zero` contrasts are
  small and non-systematic (mostly CIs containing 0) — neither decodes.
- Hint ablation: `reward_full − reward_pure` CIs contain 0 in 18/20 cells; the two
  exceptions are small negatives (B/within b=30: −0.036 [−0.067, −0.008]; A/held-out b=50:
  −0.038 [−0.068, −0.001]) — if anything the hint slightly *hurts* at higher budgets;
  consistent with the original experiment's "hint not clearly helpful".

### 5.3 Preregistered primary contrast: `reward_pure − softmax`

| Encoding · condition | b=10 | b=20 | b=30 | b=50 | b=100 |
|---|---|---|---|---|---|
| **A · within** | −0.682 [−0.750, −0.624] 0/8 | −0.714 [−0.762, −0.663] 0/8 | −0.631 [−0.697, −0.562] 0/8 | −0.439 [−0.502, −0.388] 0/8 | −0.216 [−0.274, −0.147] 0/8 |
| **A · held-out** | −0.571 [−0.716, −0.416] 0/8 | −0.589 [−0.707, −0.464] 0/8 | −0.528 [−0.629, −0.424] 0/8 | −0.467 [−0.554, −0.367] 0/8 | −0.246 [−0.311, −0.195] 0/8 |
| **B · within** | −0.697 [−0.757, −0.644] 0/8 | −0.717 [−0.768, −0.660] 0/8 | −0.586 [−0.624, −0.546] 0/8 | −0.439 [−0.505, −0.365] 0/8 | −0.172 [−0.224, −0.118] 0/8 |
| B · held-out (undecodable) | −0.071 [−0.144, +0.009] 3/8 | −0.047 [−0.120, +0.023] 4/8 | −0.054 [−0.112, −0.004] 2/8 | +0.004 [−0.023, +0.029] 5/8 | +0.025 [−0.036, +0.096] 4/8 |

(balanced-accuracy paired difference, seed-level bootstrap CI n=10,000; "0/8" = seeds with
reward > softmax). All 20 contrasts published (mac-F1 and accuracy in
`feedback_paired_contrasts.csv`).

### 5.4 Feedback events vs computational passes (reported separately, per §2.4)

| Budget | Feedback events (both methods) | Example-exposures: reward (1 pass) | Example-exposures: softmax (500 epochs) | Ratio |
|---|---|---|---|---|
| 10 | 10 (reward: 10 online events; softmax: 10 labels in one batch) | 10 | 5,000 | **500×** |
| 100 | 100 | 100 | 50,000 | **500×** |

**Equal feedback budgets do NOT imply equal compute.** The supervised model performs 500
full-batch passes over the same subset (500× more parameter-update exposure per label); the
reward model touches each example exactly once with a single scalar feedback signal. Any
"advantage" for reward would have to be won *despite* this exposure disadvantage — the
comparison is deliberately about the feedback regime, not compute parity.

### 5.5 Per-class behavior

Per-class precision/recall for all 960 cells are in `feedback_per_class.csv`. At low
budgets the reward model's errors are spread across classes (macro-F1 ≈ balanced accuracy
everywhere, differing by <0.02), i.e., no degenerate single-class solution; softmax at
budget 10 is already near-perfect per-class in A/within (per-class recall ≥0.85).

### 5.6 Determinism

Post-hoc: re-running the quick mode twice produced identical `feedback_long.csv` content
for the overlapping cells (same seeds/budgets), confirming seeded determinism of generation,
training, and evaluation.

---

## 6. Verdict against the preregistered criterion (§1)

**Verdict: NO feedback-limited advantage demonstrated.**

- At **every** budget (10–100), `reward_pure − softmax` is negative with the 95% seed-level
  CI excluding 0 in **all three decodable cells** (15/15 contrasts; 0/8 seeds positive in
  each). The criterion required the CI strictly above 0 in ≥2 of 4 cells — it is strictly
  *below* 0 in 3 cells at every budget.
- The fourth cell (B/held-out) is undecodable for all methods (encoder shortcut), so no
  method could win there; its contrasts straddle 0 as expected for two chance-level systems.
- Supervised learning is not merely ahead — it is ahead by **0.17–0.72 balanced-accuracy
  points** across the entire budget range, with 10 labels already sufficient for 0.90
  (A/within).
- What *is* demonstrated: reward-modulated learning works in the feedback-limited regime
  (beats random at every budget with CIs excluding 0, smooth monotone learning curves,
  controls at chance), but it does not and — within this design — does not come close to
  matching supervised learning on identical examples.
- Secondary findings stand as reported in §5.2 (hint not helpful; shuffled/zero at chance;
  B/heldout undecodable).

---

## 7. Limitations specific to this experiment

1. **Exposure mismatch is structural (and disclosed):** reward gets 1 pass, softmax 500
   epochs. A compute-matched variant (e.g., reward with repeated passes at equal exposures,
   or softmax capped at `budget` exposures) is the obvious follow-up; it was not preregistered
   here and is not run.
2. **B/held-out cell is undecodable** for every method, so the effective criterion family is
   3 decodable cells × 5 budgets; this makes the "≥2 of 4 cells" criterion easier to fail
   than in the full-budget experiment (documented, not changed post hoc).
3. **8 seeds** (up from 5) — still modest; all CIs are seed-level bootstrap (n=10,000).
4. **One subset draw per (seed, encoding, budget):** nested subsets control ordering, but
   subset-to-subset variance at fixed budget is not averaged out (it inflates seed-level SD
   slightly, favoring honest CIs).
5. Budgets stop at 100 of the 300-example pool; behavior between 100 and 300 (where the
   original full-budget gap was −0.03 to −0.09) is not re-measured here — the gap-narrowing
   trend is visible but no extrapolation is claimed.
6. Trial-level CIs remain approximate pseudo-replication (audit R5); inference rests on
   seed-level paired CIs.
7. Same synthetic-data scope as the rest of the submission (global disclaimer applies).
