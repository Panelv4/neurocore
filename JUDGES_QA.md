# Judges' Q&A — Neurocore Hackathon Submission

**Date:** 2026-12-24 · **Status:** living document; final answers reflect final committed results.

> **Global disclaimer:** All experiments use synthetic spiking-network data. No real EEG or
> biological neural recordings were used or validated.

---

## Scope & motivation

**Q1. Why use a spiking neural network (SNN) at all? Aren't deep networks better at everything?**
SNNs are the model class that matches the *substrate question* we care about: the project's
claim is about **learning in spiking circuits under biologically plausible feedback**, not about
SOTA tabular classification. The LIF (leaky integrate-and-fire) units with excitation,
inhibition, short-term depression, and noise are simple enough to analyze and simulate fast,
yet rich enough that reward-modulated plasticity has something to act on. For pure predictive
performance on engineered features, deep networks would indeed win — and our own results
(supervised softmax ≫ reward learning) confirm this honestly. We report that.

**Q2. Why synthetic data? Why not real EEG?**
Two reasons, both stated upfront. (1) **Integrity:** we had no access to a real, properly
licensed EEG dataset with the task structure we needed, and fabricating or mislabeling data is
unacceptable; synthetic data lets us control ground truth exactly, so we *know* when a model
cheats (e.g., the encoder shortcut we found) instead of hoping it doesn't. (2) **Diagnostic
power:** with synthetic data the causal chain from stimulus → spikes → features → label is
fully observable, which is what made the shortcut and leakage audits possible. We never claim
biological validity; the disclaimer appears on every relevant slide and document.

**Q3. What would it take to claim real-EEG validation?**
A preregistered study on a real dataset (e.g., a public motor-imagery or speech-perception
EEG benchmark) with: frozen protocol, train/test separation audited, artifact rejection
documented, comparison against established EEG baselines (CSP+LDA, shallow CNNs), ≥5 subject
runs or seeds, and performance meaningfully above chance with CIs excluding it. None of that
exists yet — it is future work, clearly labeled as such.

**Q4. Why is the task length-matched 10-way classification?**
Length-matching removes the most trivial confound (word duration) so that a model must use
spatio-temporal structure rather than counting spikes over time. Chance is exactly 0.10 by
construction, which makes every validity check crisp.

---

## Reward-modulated learning

**Q5. What exactly is "reward-modulated learning" here?**
Each presentation the decoder emits a prediction; a scalar reward is computed
(+1 correct, −1 wrong, 0 abstain) and a three-factor-style update is applied:
`Δw += η · r · (h − h̄) · (x − x̄)`-type gate — an eligibility signal from the input and the
prediction error (error − running mean) scaled by the reward. A "hint" term (small supervised
shove, scale 0.2) can be added; we test with and without it. It is *not* backpropagation:
there is no gradient through the network, no loss minimization, no full-batch passes — just
online, per-example, reward-gated updates. The reward sequence is also the signal that makes
it "biologically plausible-ish": a global scalar like a neuromodulator, not per-synapse errors.

**Q6. Why did supervised learning win so decisively?**
Because it uses the labels far more efficiently: full-batch gradient descent for 500 epochs
extracts nearly all available information from 300 labeled examples, whereas the reward rule
sees each example once with only a scalar (+1/−1) telling it what happened — roughly the
difference between reading a textbook chapter 500 times versus hearing one word of feedback
per example. Our paired seed-level tests show supervised > reward in every decodable cell
(e.g., A/within 0.997 vs 0.906; A/held-out 0.820 vs 0.762; all paired CIs exclude 0). This is
an honest negative result for the reward method, reported as the headline finding.

**Q7. Then what was the point?**
The point was to *test* the claim, not to assume it. The controlled comparison shows:
(a) reward learning genuinely learns (≫ chance in every decodable cell, paired CIs exclude 0);
(b) it does **not** beat supervised on accuracy when labels are plentiful; (c) it fails to
generalize across mapping changes exactly like every other method — the failure is the
encoder's, not the learner's. That triangulation is the scientific contribution.

**Q8. What would count as a genuine reward advantage?**
Per the preregistered criterion: `reward − supervised > 0` with a seed-level 95% CI excluding
0 in ≥2 of 4 primary cells (or ≥2 of 5 budgets in the feedback-limited experiment). It never
happened: at full budgets the contrast was negative in all four cells. The most plausible
*future* venue for an advantage is the low-feedback regime — the feedback-limited experiment
(10–100 labels) tests exactly that with identical examples for both methods; see
`FEEDBACK_LIMITED_RESULTS.md` for the result.

**Q9. Why is reward_full ≈ reward_pure (the hint didn't help)?**
Hybrid hint=0.2 vs pure: paired differences were small with CIs containing 0 in every cell —
at these label counts the hint neither helps nor hurts detectably. Conversely,
reward_shuffled (yoked but permuted rewards) collapses to chance, confirming the **reward
contingency**, not the update mechanics, drives learning.

**Q10. You evaluated rewards greedily — isn't test-time exploration part of the method?**
The as-implemented decoder has ε-greedy exploration at test time. Our frozen protocol made the
primary evaluation greedy (deterministic) for all reward variants because exploration adds
chance-level noise to test accuracy; the ablation quantified the cost: ε-greedy costs ~4
balanced-accuracy points (reward_greedy_eval − reward_full = +0.041 [0.031, 0.052],
5/5 seeds, A/within). Greedy is the *more favorable* setting for reward, and it still lost to
supervised — so the conclusion is robust to this choice.

---

## The encoder shortcut & leakage

**Q11. What was the "encoder shortcut"?**
The spike→feature encoder uses a **global, identity-based** index for each neuron, so a model
can succeed by learning *which physical units* fire for each class — a lookup keyed to the
identity of encoder neurons, not a robust representation of the stimulus. It was reachable
because the encoder's neuron indexing was consistent across train and test.

**Q12. How did you prove it, rather than just suspect it?**
Two lines of evidence. (1) The **topology-randomized** control (encoding B): the encoder
neuron↔cluster assignment is remapped with a seed not shared by train/test; every method's
generalization collapses to chance (softmax 0.820→0.136 A→B held-out; rate_centroid 0.090;
reward 0.762→0.102; every method in B/held-out lands in 0.053–0.171). If the model were
reading stimulus structure, it would survive the
remap. (2) The held-out-*stimulus* generalization test (Phases 10/11): models trained on one
word set transferred to new words only when the encoder mapping was shared — again pointing
at the mapping, not the words.

**Q13. Did you investigate leakage?**
Yes, systematically. The simulator exposes a **gateway assertion**: every feature tensor is
tagged with an opaque trial ID and a label hash; before any model sees data we assert
(tag label == true label) and assert test trial IDs never appear in training. This ran on all
14,000 trials of the main experiment (0 violations) and on every trial of both new
experiments. Split trial-ID hashes are recorded in every results file. The held-out test set
is generated from a different trial-seed base (`seed*100+13000` vs `+1000`) and a separate
stimulus instance. The original Phase-18/19 `/tmp`-only runners were flagged (audit R1) and
their conclusions were *negative* (nulls), so no positive claim rests on them.

**Q14. Is balanced accuracy hiding anything?**
Classes are exactly balanced (200 test trials, 20 per class), so balanced accuracy ≈ accuracy,
and macro-F1 tracks both (A/within: 0.997/0.951/0.893 for softmax/x5/full). We report all
three plus per-class precision/recall in `hackathon_per_class.csv`. Majority-class degenerate
answers score exactly 0.10 balanced accuracy, so the metric cannot be gamed by imbalance.

---

## Held-out topology, noise & robustness

**Q15. What does "held-out topology" mean?**
Encoding B (`topology_randomized`) remaps which encoder neuron indexes which internal cluster
using `mapping_seed = seed + 1000`, unknown to the learner. "Held-out" evaluation = train on
config X, test on config Y (X≠Y). It simulates *the same brain, re-wired* — the canonical
generalization test for a system that might be memorizing hardware identity.

**Q16. Why did nothing generalize under topology change?**
Because **every** method — supervised, reward, rate-centroid, MLP — depended on the encoder's
identity mapping; the shortcut was in the shared input pipeline, not in any one learner. This
is why we call it an encoder shortcut and why we do not claim the reward method failed where
others succeeded: everyone failed together (B/held-out: all methods 0.089–0.171).

**Q17. Your noise manipulation showed flat curves — is that a failed robustness test?**
It is an *insensitive* manipulation, and we say so: noise multipliers {1.5, 2, 3} mV moved
balanced accuracy by ≤0.5 points/unit of multiplier (|slope| ≤ 0.005, CIs include 0). We do
**not** claim robustness from this — the honest statement is "the manipulation was too weak
to conclude anything," recorded as audit item R7. The stronger evidence about limits comes from
the topology change, which *did* move scores dramatically.

---

## Reward controls & the label-shuffle anomaly

**Q18. What are the simulator's own limitations?**
The LIF network is deliberately minimal: single-compartment neurons, current-based synapses
with a simple depression model, 100 units, 300 ms trials, Gaussian current noise, and
**no plasticity during simulation** (learning happens in the decoder, not the network). It
lacks conductance-based synapses, neuromodulator dynamics, dendritic computation, and any
homology to a real cortical microcircuit; Brian2 cross-validation was not run. Conclusions
are therefore about *learning rules on spiking-derived features*, not about cortex. The
simulator's strengths are determinism (seeded trial-by-trial), an exposed ground-truth
gateway for leakage checks, and speed (thousands of trials per minute) — which is what made
the controlled comparisons and the 20-seed replication feasible.

**Q19. What did the reward-shuffled and reward-zero controls show?**
`reward_zero` (rewards always 0 → weights frozen at init): 0.159 ± 0.135 in A/within — near
chance, as a no-signal control should be. `reward_shuffled` (real reward values, permuted so
contingency is broken): 0.087–0.133 across the four cells — chance-level. Learning curves for
shuffled/zero are flat while `reward_full`/`reward_greedy` rise monotonically. Together:
learning requires *correct reward contingency*, not mere weight updates.

**Q20. The original run had label-shuffle control at 0.171 vs chance 0.10 — was that a bug?**
It was small-sample noise, now resolved. A dedicated 20-seed replication
(`LABEL_SHUFFLE_ANALYSIS.md`) reproduced the original pipeline exactly (the original 5 seeds
match to the third decimal) and found A/held-out label-shuffle = **0.108 [0.072, 0.144],
p=0.655 vs chance**. Mechanism confirmed quantitatively: the shuffled model forms random
cluster→label mappings whose per-seed accuracy is predicted by purity and fixed-point counts
(Spearman ρ = 0.70–0.91). At n=5 one seed drew a lucky mapping (0.171); at n=20 it vanishes.
We disclosed this openly rather than burying it.

**Q21. Why should anyone trust your chance-level controls?**
Because they behave like chance-level controls: random ≈ 0.096–0.097 (CIs contain 0.10),
majority ≈ 0.100, reward_zero near frozen-weight level, reward_shuffled ≈ chance, label-shuffle
≈ chance at adequate power. A pipeline that leaks labels would inflate *all* of these.

---

## Statistics & rigor

**Q22. 5 seeds — is that enough?**
For the main experiment, 5 seeds × paired seed-level bootstrap CIs gave consistent signs in
decodable cells (e.g., reward>random 5/5 seeds), but we flag low power as a limitation
(audit R3) and ran the label-shuffle replication at 20 seeds and the feedback-limited
experiment at 8 seeds (including all original seeds). Every contrast is published with its CI
rather than cherry-picked point estimates.

**Q23. Did you correct for multiple comparisons?**
The frozen protocol preregistered the primary contrast family (4 cells × reward vs
supervised) and its decision rule (≥2 of 4 CIs excluding 0). Secondary contrasts (ablations,
noise, controls) are labeled secondary and were not used for superiority claims; the
feedback-limited experiment preregisters its own family (20 paired contrasts, all published).
The original experiment carries an explicit "no multiplicity correction" caveat (audit R6).

**Q24. Trial-level bootstrap CIs — aren't trials within a seed correlated?**
Yes — trial-level CIs are approximate pseudo-replication and are labeled as such (audit R5);
they describe within-run uncertainty only. The inferential claims rest on the seed-level
paired bootstrap CIs, where the seed (data generation + training) is the unit.

**Q25. What is your "advantage criterion" and did anything meet it?**
Preregistered: reward must beat supervised with a seed-level 95% CI excluding 0 in ≥2 of 4
primary cells (full-budget experiment) — **not met** (all four contrasts negative;
verdict "no advantage demonstrated"); in the feedback-limited experiment, ≥2 of 4 cells at a
given budget (see `FEEDBACK_LIMITED_RESULTS.md` §1 and §6). No superiority claim is made
anywhere in the submission without its paired CI.

---

## Reproducibility & artifacts

**Q26. How do I reproduce your results?**
See `SUBMISSION_README.md` §Reproduction: `pip install -r requirements.txt`, then
`PYTHONPATH=. python scripts/run_hackathon_comparison.py` (main experiment, ~4 min),
`scripts/run_label_shuffle_replication.py` (label-shuffle, ~7 min),
`scripts/run_feedback_limited.py` (feedback-limited, ~15 min). All outputs are written under
`artifacts/hackathon/` with SHA-256 manifests; `pytest tests_neurocore` runs the 39 unit
tests. Every figure in the deck is generated from these outputs — no hand-made plots.

**Q27. What's in the artifact directory and how do I know it wasn't hand-edited?**
`artifacts/hackathon/hackathon_manifest.json` and the per-experiment manifests record
SHA-256 for every CSV/JSON/figure. The label-shuffle replication additionally verifies
byte-level reproduction of the original 5-seed values. Original experiment outputs are
tracked in git and were never modified during the new experiments (git status is clean for
all pre-existing files).

**Q28. What are the biggest unresolved limitations?**
(1) No real EEG — all synthetic; (2) the encoder shortcut means within-config results are
optimistic and no method generalizes across mapping changes; (3) noise manipulation too weak
to support robustness claims; (4) 5 seeds in the main experiment (partially remediated by the
two new experiments); (5) trial-level CIs approximate; (6) S2 task and Brian2-scale
simulations not run; (7) phase18/19 runners were `/tmp`-only (their claims are negative
nulls, flagged in the audit).

**Q29. Did you ever modify the model to improve scores?**
No. The frozen `EXPERIMENT_PROTOCOL.md` was written before execution and never changed;
new experiments have their own separately preregistered protocols
(`LABEL_SHUFFLE_ANALYSIS.md`, `FEEDBACK_LIMITED_RESULTS.md`). The model architecture,
decoder hyperparameters, and original artifacts are untouched — new reward variants are
script-side subclasses in the runners, not edits to `neurocore/`.

**Q30. What would you do next, given time?**
(1) Real-EEG benchmark with frozen protocol; (2) encoder redesign that removes identity
keying (e.g., connectivity-normalized features) and re-run the full comparison; (3) larger
seed counts on the main cells; (4) a genuinely informative noise/stimulus difficulty ladder;
(5) budget-matched compute curves (equal exposures, not just equal examples); (6) Brian2
cross-validation of the LIF dynamics.

**Q31. Bottom line — why is this a credible submission despite the negative result?**
Because the question (can reward-modulated learning compete?) was posed with a frozen
protocol, tested with proper controls (random, majority, shuffled-reward, zero-reward,
label-shuffle, topology-randomized encoder), answered with paired statistics, and reported
with its failures: the shortcut found, the anomaly explained, the noise test called
insensitive, and the reward advantage declared *not demonstrated*. Reproducible and honest
beats impressive and wrong.
