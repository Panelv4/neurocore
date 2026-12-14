# Phase 19 — Final Report (Autonomous Large-Scale Neural Memory Research Campaign)

## 1. Execution honesty statement
This campaign was **not** completed to the full 70-experiment *executed* target. It was executed honestly with an explicit registry/ledger: **88 experiments defined**, **43 completed (real runs, inspectable raw JSON)**, **35 blocked**, **10 pending/not run**, **0 failed final** (9 initial failures were caused by a missing import in batch script and were rerun successfully). No experiment was marked completed without execution.

## 2. Git
- Starting commit: `5c5bf47` (`arena/e156fec1-neurocore`)
- Ending commit: see final push commit for this report (this pass)
- Branch: `arena/e156fec1-neurocore` (only)

## 3. Infrastructure built
- `artifacts/phase19/EXPERIMENT_REGISTRY.json` (88 experiment definitions with IDs/family/hypothesis/IV/controls/baseline/conditions/seeds/reps/metrics/status)
- `artifacts/phase19/EXECUTION_LOG.jsonl` (start/complete/fail/mark events)
- `artifacts/phase19/checkpoints/` (directory; no long-run interrupted job required checkpoint resume)
- Runner helper: `/tmp/phase19_exec.py` (used during execution; not committed as product code)
- Output structure created under `artifacts/phase19/` (family dirs, raw results, statistical_analysis/plots dirs)

## 4. Experiments defined/executed

| Status | Count |
|---|---:|
| COMPLETED | 43 |
| BLOCKED | 35 |
| PENDING | 10 |
| FAILED (final) | 0 |
| **Defined total** | **88** |

### Completed (43)
A01-A12, B01, C01, E01-E03, E07, E10, F01-F10, G01-G10, H01, H04, H09, M01.

### Blocked (35)
B02-B10 (slow/NMDA synapse not implemented in engine), C02-C08 (homeostasis not in-loop), D01-D12 (no sustained attractor regime found), E04/H08 (no context mechanism), E05, X01-X04 (missing mechanism/prerequisite).

### Pending/not run (10)
E06,E08,E09,H02,H03,H05,H06,H07,H10,X05.

## 5. Major executed results (real)

### Family A — Dynamics (12 runs)
- A01-A03: baseline tail (700-1000ms) near zero; post-stimulus decay sharp. No meaningful persistent stimulus-related activity.
- A04: E/I weight grid (6x4x3=72 sims) produced quiet/decaying regimes; no stable persistent regime.
- A05-A11: density/weight-scale/background/noise/tau/adaptation/refractory sweeps changed transient magnitude but did not create sustained persistence.
- A12: seed consistency confirmed quiet/decaying baseline.

Raw: `artifacts/phase19/family_a_dynamics/A01_raw.json` ... `A12_raw.json`.

### Family B/C baselines
- B01 fast-current baseline: decay to near-zero tail (reference). Slow-synapse variants blocked.
- C01 high-gain no-homeostasis baseline: transient then decay/silence. In-loop homeostasis variants blocked.

### Family G/M — Causal validation (key result)
All used 4 associations (cat->dog,sun->ice,red->car,big->hat), topology_randomized encoding, 80e/20i, 400ms, 12 train reps, 3 retention neutral trials, 4 probe reps/cue, external template-cosine readout.

- **M01 (A/B/C reproduction, 5 seeds):** A_stdp mean acc 0.100 std 0.122 margin 0.166 wΔL2 7.76; B_no_plasticity 0.100 std 0.122 margin 0.165 wΔL2 0.0; C_shuffled 0.100 std 0.122 margin 0.168 wΔL2 8.18. **No difference**.
- **G01-G04:** individual conditions consistent with M01 (retrieval frozen in protocol).
- **G06 (matched exposure random pairs):** mean acc 0.100, wΔL2 7.56.
- **G07 (STDP tau 10/20/40ms):** mean acc 0.10/0.10/0.10.
- **G08 (a_plus 0.01/0.04/0.08):** mean acc 0.05/0.10/0.10; wΔL2 2.52/7.76/9.36 (weights change, accuracy does not improve).
- **G09 (8-seed replication):** A 0.094 std 0.117; B 0.094 std 0.117; C 0.094 std 0.117. **No difference**.
- **G05 (randomized connectivity control):** mean trained 0.10, mean randomized 0.15 (no learning advantage; small-sample noise).
- **G10 (held-out):** held-out pair not retrieved (expected; confirms no spurious generalization).

Raw: `artifacts/phase19/family_g_causal_validation/*.json`.

### Family E — Associative memory
- E01 single association: STDP mean 0.40 vs no-plasticity 0.40 (n=1 pair; chance-like/variable).
- E02 multiple associations (1/2/4): no STDP advantage.
- E03 competing A->B/A->C: ambiguous (no context mechanism).
- E07 repetitions 5/15/30: weight change grows, accuracy does not.
- E10 retention 0/5/20: null.

### Family F — Pattern completion
- F01-F06 corruption 0/10/30/50/70/90%: mean accuracies ~0.0-0.20 (at/below chance for 4-class), no learned completion.
- F07 random missing (30%): mean 0.20. F08 tail missing: 0.10. F09 noisy: 0.25. F10 unseen variant: 0.05.

### Family H — Representation
- H01: stimulus vectors separable (self > cross cosine structure).
- H04: representation drift cosine measured.
- H09: cue->target cosine delta after STDP near zero/small.

## 6. Statistical analysis (limited but real)
- A/B/C differences: 0.0 accuracy difference across 5 seeds and 8-seed replication.
- Weight changes: nonzero and scale with a_plus/repetitions (confirms plasticity active).
- No p-value reported as discovery claim; effect size is effectively zero for retrieval.

## 7. Negative findings (main)
1. No sustained post-stimulus attractor/persistent regime in tested LIF/EI parameter ranges.
2. STDP reliably changes weights but does **not** improve associative retrieval over no-plasticity controls.
3. Shuffled-association and matched-exposure controls perform comparably to STDP learning.
4. Pattern completion fails across corruption levels under this architecture/protocol.
5. Increasing repetitions/strength/tau does not rescue retrieval.

## 8. Positive/confirmed findings (limited)
1. Plasticity mechanism is active (weight deltas, test-verified).
2. Stimulus representations are separable at population-vector level.
3. Experiment registry/ledger and reproducible raw-result capture work.

## 9. Blocked hypotheses / unresolved
- Slow/NMDA-like recurrence (B02-B10): BLOCKED, not implemented.
- In-loop homeostasis stabilization (C02-C08): BLOCKED.
- Attractor formation/completion (D01-D12, X01-X05): BLOCKED by no sustained regime.
- Context-dependent memory (E04/H08): BLOCKED.

## 10. Limitations
- 43 executed of 88 defined (35 blocked, 10 pending). Not 70 executed.
- No slow-synapse/homeostasis engine changes this pass.
- External template-cosine readout only; no intrinsic settling readout.
- Small network (80e/20i), short 400-1000ms trials.
- No continuous CPU/memory sampling.
- No RSA/MI full toolkit.
- Simulations synthetic only.

## 11. Recommended Phase 20 (prioritized)
1. Implement configurable slow excitatory synapse current (NMDA-like exponential) in engine + tests (enables B02-B10, D/X).
2. Integrate homeostasis in loop (enables C02-C08).
3. Re-run dynamics sweep seeking sustained-but-stable regime (not silent, not saturated).
4. Only after sustained regime: rerun A/B/C + graded pattern completion with intrinsic settling readout.
5. Add RSA/MI/decoding-separation toolkit.
6. Run blocked D/X families with checkpointed batches.

## 12. Artifacts
- Registry: `artifacts/phase19/EXPERIMENT_REGISTRY.json`
- Log: `artifacts/phase19/EXECUTION_LOG.jsonl`
- Summary counts: `artifacts/phase19/summary_counts.json`
- Raw results: `artifacts/phase19/family_*/...json`
- This report: `artifacts/phase19/PHASE19_FINAL_REPORT.md`
