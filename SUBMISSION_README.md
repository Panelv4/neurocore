# Neurocore — Hackathon Submission README

**Date:** 2026-12-24 · **Repository:** `https://github.com/panelv4/neurocore`
**Branch:** `arena/045475e8-neurocore`

> **Disclaimer (verbatim, applies to every experiment in this submission):**
> All experiments use synthetic spiking-network data. No real EEG or biological neural
> recordings were used or validated.

---

## 1. Summary

We asked a single, falsifiable question: **can reward-modulated learning — a biologically
plausible, online, scalar-feedback rule — compete with ordinary supervised learning when
both see the same labeled examples?** We built a frozen, preregistered protocol; ran a
controlled comparison of 12 methods over 5 seeds × 2 encoder configurations × 5 evaluation
conditions (600 evaluated cells); and followed up with two new experiments: a 20-seed
replication that resolved a statistical anomaly, and a feedback-limited experiment (8 seeds,
budgets 10–100) that tests the regime where reward learning could plausibly win.

**The honest headline: reward-modulated learning genuinely learns — but supervised learning
won every accuracy contest, including the low-feedback regime.** We report that negative
result with paired seed-level confidence intervals, alongside the controls, ablations,
failure analyses, and an audit trail that lets anyone reproduce every number.

## 2. Research question & why it matters

Biological brains cannot do backpropagation. Reward-modulated (three-factor-style) learning
— a global scalar feedback signal gating local updates — is one of the leading candidate
mechanisms for how real circuits learn. The hackathon question is whether such a rule can
*compete* with the machine-learning default (supervised gradient descent) in a controlled
spiking-network setting. Answering it honestly requires exactly the kind of controlled
comparison, validity controls, and negative-result reporting this submission provides.

## 3. Methodology (one paragraph + pointers)

Synthetic stimuli (10 length-matched words; chance = 0.10) drive a 100-unit LIF spiking
network (80E/20I, 300 ms, noise 0.8 mV, plasticity off during simulation); spike features
(`combined` mode, neuron-index feature set) feed fixed-budget decoders. Two encoder
configurations — **A `fixed_global`** and **B `topology_randomized`** (remapped encoder
identity, the shortcut control) — × within-config and held-out-config evaluation. Twelve
methods: random, majority, rate-centroid, supervised softmax & MLP, label-shuffle control,
and five reward variants (full, pure, greedy-eval, shuffled-reward control, zero-reward
control) plus an ×5-pass ablation. Primary metric: balanced accuracy (macro-F1 reported
alongside); inference: seed-level paired bootstrap CIs (n=10,000), trial-level CIs labeled
approximate. A gateway assertion checks label/trial-ID integrity on every trial. Full
protocol: `EXPERIMENT_PROTOCOL.md` (frozen before execution).

**Follow-up experiments** (each with its own preregistered protocol, original outputs
untouched):
- `LABEL_SHUFFLE_ANALYSIS.md` — 20-seed replication of an unexplained control anomaly.
- `FEEDBACK_LIMITED_RESULTS.md` — reward vs supervised at 10/20/30/50/100 labels, 8 seeds,
  identical examples per method, feedback events reported separately from compute.

## 4. Main results

**Validity first:** random ≈ 0.09 (CI contains 0.10), majority = 0.100, label-shuffle ≈
chance at 20 seeds, reward-shuffled ≈ chance, reward-zero ≈ frozen-weight level, gateway
leakage assertion passed on all 14,000+ trials, split hashes recorded per cell, determinism
verified.

**1. Supervised > reward, decisively (full-budget experiment, bal-acc, 5 seeds):**

| Cell | random | reward_full | softmax | paired reward−softmax (95% CI) |
|---|---|---|---|---|
| A · within | 0.092 | 0.906 ± 0.043 | **0.997 ± 0.007** | −0.091 [−0.122, −0.060] |
| A · held-out | 0.089 | 0.762 ± 0.137 | **0.820 ± 0.153** | −0.058 [−0.096, −0.020] |
| B · within | 0.092 | 0.916 ± 0.047 | **0.997** | −0.081 [−0.118, −0.046] |
| B · held-out | 0.089 | 0.102 ± 0.052 | 0.136 ± 0.110 | −0.034 [−0.124, 0.042] |

Preregistered advantage criterion (≥2 of 4 cells with CI strictly above 0): **not met —
"no advantage demonstrated."** Reward nonetheless beat random by +0.67…+0.82 (CIs excluding
0, 5/5 seeds) in every decodable cell: the rule works; it is just outperformed.

**2. The encoder shortcut (key diagnostic):** under topology randomization (B · held-out),
**every** method — supervised, reward, rate-centroid, MLP — collapses to chance
(0.053–0.171). Within-config scores are optimistic because models can key on encoder-neuron
identity; no method generalizes across the mapping change.

**3. Label-shuffle anomaly resolved (20 seeds):** the original A/held-out control value
0.171 (n=5) replicated as **0.108 [0.072, 0.144], p=0.655 vs chance** — small-sample noise
from a high-variance control. Mechanism confirmed quantitatively: shuffled labels produce
random cluster→label mappings whose per-seed accuracy is predicted by purity and fixed-point
counts (Spearman ρ = 0.70–0.91).

**4. Feedback-limited experiment (8 seeds): NO advantage at any budget.**
`reward_pure − softmax` is negative with CIs excluding 0 in all 15 decodable-cell contrasts
(0/8 seeds positive), though the gap narrows from −0.68 (b=10) to −0.22 (b=100) in A/within.
Supervised needs only **10 labels** to reach 0.903 (A/within); reward reaches 0.221 at 10
labels and 0.780 at 100 — real learning, but far behind. Equal feedback ≠ equal compute:
softmax gets 500× more example-exposures (reported separately throughout). Reward > random
at every budget with CIs excluding 0; controls at chance.

**5. Ablations:** test-time ε-greedy exploration costs reward ~4 points (+0.041
[0.031, 0.052] greedy vs ε-greedy, 5/5 seeds); the supervised hint adds nothing detectable
(CIs include 0 everywhere); ×5 passes help reward within-config (+0.045) but not held-out;
broken reward contingency → chance.

**6. Noise manipulation was too weak to conclude anything** (|slope| ≤ 0.005/unit) —
reported as insensitive, **not** as robustness.

## 5. Limitations (complete, short list)

1. **All synthetic — no real EEG; no biological validation** (see disclaimer).
2. **Encoder shortcut:** within-config results are optimistic; nothing generalizes across
   mapping changes (B/held-out undecodable for all methods).
3. Main experiment: 5 seeds (remediated to 20 and 8 for the two follow-ups), no
   multiplicity correction on secondary contrasts, trial-level CIs approximate.
4. Noise manipulation insensitive; S2 task & Brian2 simulations not run.
5. Feedback-limited comparison is feedback-matched, not compute-matched (500× exposure gap;
   disclosed, not hidden).
6. Phase-18/19 runners were `/tmp`-only (audit R1) — their claims are negative nulls only.

## 6. Reproduction

```bash
git clone https://github.com/panelv4/neurocore.git && cd neurocore
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# unit tests (39 tests)
PYTHONPATH=. .venv/bin/python -m pytest tests_neurocore -o addopts= -q

# main experiment (~4 min)  → artifacts/hackathon/ (manifest with SHA-256)
PYTHONPATH=. .venv/bin/python scripts/run_hackathon_comparison.py

# label-shuffle replication (~7 min) → artifacts/hackathon/label_shuffle_replication/
PYTHONPATH=. .venv/bin/python scripts/run_label_shuffle_replication.py

# feedback-limited experiment (~7 min) → artifacts/hackathon/feedback_limited/
PYTHONPATH=. .venv/bin/python scripts/run_feedback_limited.py

# regenerate the deck (requires python-pptx)
PYTHONPATH=. .venv/bin/python scripts/build_hackathon_presentation.py
```

## 7. Artifact locations

| What | Where |
|---|---|
| Main results (per-seed, summary, contrasts, per-class, curves, noise slopes) | `artifacts/hackathon/*.csv` |
| SHA-256 manifests (main / label-shuffle / feedback-limited) | `artifacts/hackathon/hackathon_manifest.json`, `…/label_shuffle_replication/replication_manifest.json`, `…/feedback_limited/feedback_manifest.json` |
| All figures (PNG + PDF, generated from the CSVs) | `artifacts/hackathon/plots/`, `…/label_shuffle_replication/plots/`, `…/feedback_limited/plots/` |
| Audit, protocols, results, Q&A | `HACKATHON_AUDIT.md`, `EXPERIMENT_PROTOCOL.md`, `EXPERIMENT_RESULTS.md`, `LABEL_SHUFFLE_ANALYSIS.md`, `FEEDBACK_LIMITED_RESULTS.md`, `JUDGES_QA.md` |
| Run logs | `artifacts/hackathon_run_output.txt`, `artifacts/label_shuffle_replication_run.txt`, `artifacts/feedback_limited_run.txt` |
| Presentation | `NEUROCORE_HACKATHON_PRESENTATION.pptx` (14 slides; built by `scripts/build_hackathon_presentation.py` from the real plots) |

## 8. Novelty

- A **preregistered, controlled three-way comparison** (supervised vs reward vs baselines)
  in a spiking-network pipeline with automated leakage assertions — with the negative result
  published rather than buried.
- **Discovery and quantification of an encoder shortcut** (identity-keyed features), using
  topology randomization as a causal control that collapses *all* methods to chance.
- A **mechanism-level explanation of a statistical anomaly** (label-shuffle control):
  random cluster→label mappings, verified across 20 seeds with purity/fixed-point
  predictions (ρ 0.70–0.91).
- A **feedback-limited comparison** (10–100 labels) with feedback events reported separately
  from computational exposure — the regime where reward learning was supposed to win, tested
  head-to-head with identical examples.

## 9. Future work

1. Real-EEG benchmark under a frozen protocol (preregistered, with proper baselines).
2. Encoder redesign removing identity keying; re-run the full comparison.
3. Compute-matched reward vs supervised curves (equal exposures, not equal examples).
4. ≥20 seeds on the main cells; multiplicity-adjusted secondary inference.
5. Informative difficulty/noise ladder; S2 task; Brian2 cross-validation.

## 10. Success criteria (what we optimized for)

Reproducible, scientifically honest, clearly communicated investigation — not the highest
accuracy. Every claim in this submission is backed by a committed artifact, a preregistered
criterion, and a paired confidence interval; every failure (shortcut, anomaly, insensitive
manipulation, lost contest) is on the record.
