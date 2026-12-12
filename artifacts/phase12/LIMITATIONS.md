# Phase 12 Limitations

1. **Replication depth below spec target.** Spec requested >=20 independent runs and multiple held-out topologies per run. Executed: 5 runs, 6 topologies/run, 1 held-out topology/run (same as Phase 11). S2 Condition C population-invariant held-out accuracy is unstable across runs (0.185–0.513), so the mean (0.381) is not a precise estimate.

2. **Stimulus controls are partial.** S1 controls length but not char composition/gain (input-stats coarse baseline still 0.90, charfreq 1.00). S2 controls length+charfreq+gain but is an order-only test with a single character multiset ({o,p,s,t}) and one stimulus family; generalization to other anagram sets not tested.

3. **Input-statistics baseline is a diagnostic, not a matched-capacity neural model.** It proves stimulus identifiability from stats. It does not prove the neural decoder uses those exact stats. The comparison is interpretive.

4. **No per-trial raw prediction rows saved for Phase 12 main matrix.** Compact per-run confusion matrices/per-class metrics saved (`RAW_PREDICTIONS_SUMMARY.json`); regeneration is deterministic via script+seeds.

5. **Temporal RNN not rerun; temporal conv remained at chance.** Cannot rule out temporal information with better models/features.

6. **No new modality ablation / no full feature-family decomposition beyond neuron_index vs population_invariant.** Population-invariant features are a mixed bundle (rate distribution + total count + E/I + population-rate/LFP temporal summaries).

7. **S2 anagram "order" signal is confounded with encoder position sensitivity by design.** The encoder uses position index `i`; order differences are real input differences. The question tested is whether that signal survives random mapping + population dynamics + population-invariant readout + held-out topology. It partially does in some runs, but unreliably.

8. **Small synthetic network (80e/20i, 300 ms).** No scaling study.

9. **No real neural data, no biological validation.** Synthetic simulator only.

10. **Multiple comparisons not formally corrected family-wise.** Primary comparisons preregistered; others exploratory.

11. **Metadata-only control uses 3-class toy set (provenance documented).** Not the same class count as main experiments.

12. **No independent codebase replication outside this environment.** 
