# Phase 12 Initial Audit

Date: 2026-12-11  
Branch: `arena/e156fec1-neurocore` (HEAD `53e24c0`, Phase 11)  
Scope: actual code + Phase 10/11 artifact inspection. No reliance on prior report text alone.

## Artifacts/code inspected

- `artifacts/phase11/PHASE11_FINAL_REPORT.md`, `ENCODER_AUDIT.md`, `REPRESENTATION_AUDIT.md`, `LEAKAGE_AUDIT.md`, `POPULATION_FEATURE_ANALYSIS.md`, `NEGATIVE_CONTROLS.md`, `STATS_REPORT.md`, `EXPERIMENT_MANIFEST.json`, `ENCODER_MAPPING_AUDIT.json`, `CONDITION_C_RESULTS.json`
- `neurocore/simulator/engine.py` (`StimulusConfig`, `LinguisticEncoder`, `Simulator.run_trial`)
- `neurocore/decoder/base.py` (feature extraction)
- `neurocore/observation_gateway/gateway.py` (forbidden/allowed fields)
- `neurocore/experiments/splits.py`, `neurocore/experiments/controller.py`
- `neurocore/evaluation/runner.py`, `neurocore/evaluation/metrics.py`
- Phase 10 artifacts referenced by Phase 11 report (`artifacts/large_scale_validation/*` exists)

## Phase 11 result under audit

Condition C (topology_randomized mapping, held-out topology, 5 runs, 10 stimuli, chance 0.10):
- neuron_index softmax: 0.257 ± 0.040
- population_invariant softmax: 0.506 ± 0.079 (range 0.368–0.585)
- within-topology population_invariant softmax: 0.922 ± 0.024

The question: is the 0.506 held-out-topology population-invariant signal a genuine population-dynamics representation, or explained by simple stimulus statistics / simulator shortcuts?

## Audit findings (evidence-based)

### A1. Stimulus set is confounded by length (CRITICAL)

Phase 11 stimuli: `cat,dog,sun,car,tree,book,fish,bird,hand,rain`.

| Stimulus | Length | char_gain sum | char_gain mean |
|---|---:|---:|---:|
| cat | 3 | 2.68 | 0.893 |
| dog | 3 | 1.96 | 0.653 |
| sun | 3 | 2.28 | 0.760 |
| car | 3 | 2.60 | 0.867 |
| tree | 4 | 2.88 | 0.720 |
| book | 4 | 3.08 | 0.770 |
| fish | 4 | 3.04 | 0.760 |
| bird | 4 | 3.08 | 0.770 |
| hand | 4 | 2.84 | 0.710 |
| rain | 4 | 3.04 | 0.760 |

- 4 stimuli have length 3, 6 have length 4. Class counts are balanced per stimulus but the two length groups are unequal (4 vs 6).
- Length directly controls number of encoder pulses (`for t_idx, ch in enumerate(tokens...)` in `LinguisticEncoder.encode()`), so total injected current scales with character count. This affects total spike count / mean firing rate — exactly the signals exposed by population-invariant features.
- Confusion-matrix decomposition (Condition C, population_invariant softmax, all 5 runs): cross-length-group errors were only 8/400, 2/400, 2/400, 7/400, 12/400 (2.0%, 0.5%, 0.5%, 1.8%, 3.0%). Almost all errors were within-length-group. The model near-perfectly separates 3-char from 4-char stimuli.
- Implication: a large fraction of the 0.506 accuracy is attributable to length-driven total-activity differences, not complex representation.

### A2. Character-gain is a deterministic character property (HIGH)

`char_gain = 0.6 + 0.4 * ((ord(ch) % 10) / 10.0)` is deterministic by character and is NOT randomized by mapping_seed/mode. Different stimuli have different gain sums/means. This provides a stimulus-statistics signal independent of the mapping.

### A3. Character composition is stimulus-unique (HIGH)

A trivial input-statistics feature vector (length, sum_gain, mean_gain, std_gain, ord sum, mean ord, unique char count, 26-dim char frequency) makes every stimulus unique. Pairwise distances are non-zero for all pairs; length-group separation is extreme (distance ~70-122 across groups vs ~2-33 within groups). An input-statistics-only classifier can trivially identify stimuli from these stats.

### A4. Encoder projection is stimulus+mapping_seed specific but base normalization leaks distributional structure (MEDIUM)

In randomized modes, `proj = rng.normal(...)` is seeded by `sha256(mapping_seed|stimulus)`. So per topology (different mapping_seed) the projection changes. However, `base` is built from char-index hits (randomized per mapping) plus `abs(proj)`, then normalized by `base.max()`. The *distribution* of base values (sparsity, mean, std after normalization) can still vary by stimulus because the number/placement of char hits depends on stimulus length/chars and the projection is stimulus-specific. This can create population-level rate-distribution signatures even when neuron identity is permuted.

### A5. Tonic component is always present (MEDIUM)

`pattern += (base * cfg.pulse_current_nA * 0.15)[:, None]` adds tonic input over the full duration for every stimulus. Pulse component adds per-character pulses. Total drive = tonic + pulse_count * pulse_width * char_gain * base. Length affects pulse_count; char identity affects char_gain.

### A6. Population-invariant features expose total-activity statistics (HIGH)

`extract_observation_features(..., feature_set='population_invariant')` includes mean/std/min/max/median/quantiles/histogram of per-neuron rates, total spike count, sparsity, E/I rates, population-rate temporal mean/std/min/max/bins, LFP mean/std/min/max/bins. These are all sensitive to total input drive. None are "forbidden", but they make the length/drive confound available to the decoder.

### A7. Trial/stimulus balance (LOW)

10 stimuli, 20 trials per stimulus per topology in Phase 11 — balanced. But length groups are unbalanced (4 vs 6 classes). Not a label-balance bug, but a stimulus-design confound.

### A8. No label/seed/mapping leak found in observation path (PASS)

Gateway allowlist/forbidden fields block stimulus/label/seed/mapping/config/connectivity. Phase 11 runtime assertions checked forbidden fields and split disjointness. Duplicate-leakage check passed (0 duplicates / 148,320 rows).

### A9. Phase 11 control discrepancies requiring reconciliation (MEDIUM)

- **Metadata-only control:** reported accuracy 0.333 with chance 0.333. The report states "3-class toy test" in text but the main experiment is 10-class. Provenance: `run_metadata_only_control()` in `scripts/run_phase11_validation.py` uses `stimuli=['cat','dog','sun']` (3 classes, 30 samples). This is a different class count than the main experiment; not a bug but must be labeled clearly.
- **Permutation control unpermuted accuracy 0.8625:** reported for population_invariant in the negative-control block. Main Condition C held-out population_invariant softmax is 0.506. Provenance: permutation control was run on a single topology/config (`encoding_mode='topology_randomized', mapping_seed=12345`, 1 topology, 20 trials/stimulus, 60/40 split) — i.e., within-topology/mapping-consistent evaluation, not held-out topology. This matches the within-topology Condition C population_invariant softmax (~0.922 across 5 runs; 0.863 in that single small control). The discrepancy is explained by evaluation scope (within-topology vs held-out-topology), but Phase 11 report did not make this explicit enough.

### A10. Simple input-statistics baseline was not run in Phase 11 (HIGH)

Phase 11 did not test whether a decoder given only stimulus-side statistics (length, char gains, char frequencies, total input pulses) could match neural-decoder performance. Given A1-A3, this is mandatory.

## Suspected confounds / shortcuts (ranked)

1. **Stimulus length -> pulse count -> total activity** (critical, likely dominant).
2. **Character-gain sum/mean -> input amplitude** (high).
3. **Character composition / frequency -> base pattern distribution** (high).
4. **Stimulus-specific projection seeded by hash(mapping_seed|stimulus)** creating unique per-stimulus distributional signatures even under random mapping (medium).
5. **Unequal length-group class counts (4 vs 6)** (medium).
6. **Within-topology evaluation leakage in some controls** (reporting/provenance confusion, not decoder leak).

## Required Phase 12 actions

- Build length-matched stimulus sets (same char count).
- Build char-frequency/composition-controlled sets.
- Run input-statistics-only baseline (no neural simulation) and compare to neural decoder.
- Run neural decoder on controlled stimuli under Condition C (and A/B as reference).
- Decompose Condition C performance by length group and within-group.
- Reconcile Phase 11 control provenance explicitly.
- Add permutation-invariance mathematical test (`F(X)==F(P(X))`).
- Keep claims bounded.
