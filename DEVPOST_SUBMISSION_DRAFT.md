# Neurocore — Devpost Submission Draft (prepared 2026-12-24)

> Prepared for manual entry. Nothing here has been submitted. Synthetic-data disclaimer
> preserved verbatim. No unsupported scientific claims.

---

## Field plan

| Devpost field | Content |
|---|---|
| Project name | Neurocore: Reward-Modulated vs Supervised Learning in a Spiking Network |
| Tagline | Can biologically plausible reward learning compete with supervised learning? We tested it honestly — supervised won. |
| Presentation attachment | `NEUROCORE_HACKATHON_PRESENTATION.pptx` (14 slides, 1.4 MB) |
| Image gallery (screenshots) | `artifacts/hackathon/devpost_screenshots/neurocore_learning_curve.png` (2197×938) · `neurocore_feedback_comparison.png` (3429×924) · `neurocore_reward_ablation.png` (2201×936) — byte-identical exports of committed plot artifacts |
| Documentation / external link | https://github.com/panelv4/neurocore/blob/arena/045475e8-neurocore/SUBMISSION_README.md (verified resolving) |
| Additional links | Repository: https://github.com/panelv4/neurocore |
| Built-with tags | Python, NumPy, SciPy, Matplotlib, Pandas, spiking neural network (LIF), reward-modulated learning, scikit-learn-style evaluation, pytest |
| Acknowledgments | Approved factual text (user-selected 2026-12-24) — see final section |

---

## Project story (draft — concise explanation of Neurocore + README reference)

**What it is.** Neurocore tests one falsifiable question: can reward-modulated learning —
a biologically plausible, online rule that updates from a single scalar feedback signal —
compete with ordinary supervised training when both see the *same* labeled examples?

**How we tested it.** Synthetic stimuli (10 length-matched words; chance = 0.10) drive a
100-unit leaky integrate-and-fire spiking network. A frozen, preregistered protocol runs
12 methods (supervised softmax/MLP, five reward variants, and random, majority,
rate-centroid, label-shuffle, shuffled-reward and zero-reward controls) across 2 encoder
configurations × 5 evaluation conditions × 5 seeds (600 evaluated cells), with automated
label-leakage assertions on every trial and seed-level paired bootstrap confidence
intervals. Two preregistered follow-ups extend this: a 20-seed replication that resolves a
statistical anomaly, and a feedback-limited experiment (8 seeds, budgets 10–100 labels)
testing the regime where reward learning was supposed to win.

**Headline results (honest).**
1. Reward-modulated learning genuinely learns — it beats random and every control with
   CIs excluding 0 at every label budget.
2. Supervised learning outperforms reward learning in every decodable cell, including the
   10-label regime (preregistered advantage criterion: not met).
3. Neither approach generalizes to unseen encoder mappings — all methods collapse to
   chance when the encoder wiring is remapped (the shortcut was in the shared input
   pipeline).
4. Reward learning did not demonstrate an advantage, including in the feedback-limited
   experiments.

**Validity controls.** Random/majority/label-shuffle/shuffled-reward/zero-reward controls
all behave as chance-level controls should; split hashes and leakage assertions recorded;
all figures generated from committed CSVs with SHA-256 manifests; fresh-clone reproduction
verified (result CSVs byte-identical).

> **Disclaimer (verbatim):** All experiments use synthetic spiking-network data. No real
> EEG or biological neural recordings were used or validated.

Full methodology, results, limitations and reproduction steps:
[SUBMISSION_README.md](https://github.com/panelv4/neurocore/blob/arena/045475e8-neurocore/SUBMISSION_README.md)
· Judges' Q&A: `JUDGES_QA.md` · Feedback-limited results: `FEEDBACK_LIMITED_RESULTS.md`

---

## Attachments inventory (all verified present)

| File | Size | Verification |
|---|---|---|
| `NEUROCORE_HACKATHON_PRESENTATION.pptx` | 1,417,824 B | 14/14 slides, 9 real plot images, verbatim disclaimer 14/14, opens with python-pptx |
| `artifacts/hackathon/devpost_screenshots/neurocore_learning_curve.png` | 200,373 B | SHA-256 identical to `plots/fig4_learning_curves.png` |
| `artifacts/hackathon/devpost_screenshots/neurocore_feedback_comparison.png` | 355,090 B | SHA-256 identical to `feedback_limited/plots/flfig1_budget_curves.png` |
| `artifacts/hackathon/devpost_screenshots/neurocore_reward_ablation.png` | 95,787 B | SHA-256 identical to `plots/fig3_reward_ablation.png` |

## Acknowledgments — FINAL (user-approved 2026-12-24)

No required acknowledgment wording existed in the repository; the user selected the
factual option built strictly from verified repo evidence (MIT LICENSE file, git history,
absence of any dataset/funding references). Use this text verbatim in the Devpost
Acknowledgments field:

> Neurocore is released under the MIT License (© 2026 Neurocore / Neural Signal Catcher
> contributors). All experiments use synthetic spiking-network data — no real EEG or
> biological neural recordings were used or validated. No external datasets, funding, or
> institutional affiliations were used.

Nothing here invents contributors, collaborators, funding, datasets, or affiliations.

---

## Manual entry checklist (user fills the form; nothing submitted by the assistant)

1. [ ] Open the NeuroAI Hackathon submission form (My Projects → draft).
2. [ ] Inspect all fields first (per mission Phase 6).
3. [ ] Project name / tagline: from the field plan above.
4. [ ] Upload `NEUROCORE_HACKATHON_PRESENTATION.pptx` — wait for processing to finish.
5. [ ] Upload the 3 PNGs from `artifacts/hackathon/devpost_screenshots/` to the image
   gallery — wait for processing; confirm thumbnails render.
6. [ ] Paste the project story from this draft (includes the verbatim disclaimer).
7. [ ] Documentation link:
   https://github.com/panelv4/neurocore/blob/arena/045475e8-neurocore/SUBMISSION_README.md
   — click-test it (verified resolving on 2026-12-24).
8. [ ] Paste the Acknowledgments text above verbatim.
9. [ ] Built-with tags: Python, NumPy, SciPy, Matplotlib, Pandas, spiking neural network,
   reward-modulated learning, pytest.
10. [ ] Final review screen: confirm no unsupported scientific claims; disclaimer visible;
    attachments all processed — **then stop and request explicit approval before
    Submit/Publish.**
