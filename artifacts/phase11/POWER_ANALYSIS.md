# Phase 11 Power / Precision Analysis (Lightweight)

## Scope

This is a lightweight precision/power note for the executed Phase 11 run. It is not a clinical power calculation and not a claim of biological detectability.

## Executed design

- Stimuli (classes): 10
- Chance accuracy: 0.10
- Topologies per run: 6 (4 train / 1 val / 1 test)
- Trials per stimulus per topology: 20
- Trials per topology: 200
- Held-out test trials per run: 200 (1 topology × 10 stimuli × 20 reps)
- Held-out train trials per run: 800
- Independent runs per condition: 5
- Conditions: 3 (A/B/C)
- Feature sets evaluated: neuron_index, population_invariant, combined
- Total unique simulation trials: 18,000 (3 × 5 × 6 × 200)

## What this design can detect

- **Large effects** (e.g., 0.95 vs 0.10, as in Phase 10/A/B neuron-index) are detectable with very high confidence. A 200-trial test set has standard error ~0.015 for accuracy near 0.95; run-to-run SD observed was 0.002–0.03.
- **Moderate effects** (e.g., 0.50 vs 0.10, as observed for Condition C population-invariant softmax) are detectable. With 200 test trials, SE is ~0.035 at p=0.5; across 5 runs the observed SD was 0.079, giving a run-level SE of ~0.035. The mean 0.506 is far above chance but the confidence interval is wide.
- **Small effects** (e.g., 0.13 vs 0.10) are not reliably distinguishable from chance with 5 runs / 200 test trials per run. Condition C neuron-index softmax mean was 0.257 (above chance) but this reflects residual mapping leakage/structure? Or limited signal? The design can detect it as above chance but cannot precisely characterize it.

## Precision notes

- Primary uncertainty should be interpreted at the **run/topology cluster level** (n=5 runs). Trial-level bootstrap CIs (reported per run in raw results) are approximate and can overstate precision because trials within a topology share topology/mapping structure.
- The held-out topology count per run is 1 test topology. This is a limitation: topology-level variance is only sampled across runs, not within a run.
- For 10 classes and 200 test trials, each class has 20 test trials per run (200 class-trials total across 5 runs).

## Limits

- Not powered for subtle biological-effect claims.
- Not powered to tightly estimate small above-chance effects under Condition C.
- No correction for all pairwise model/condition comparisons was applied as a formal family-wise procedure; results should be read as pre-registered primary comparisons (A vs B vs C for selected decoders/feature sets) plus exploratory model comparisons.
- Larger topology counts/runs would be needed for narrow confidence intervals on Condition C population-invariant performance.

## Recommendation

If this line is pursued, next scale-up should increase independent runs and held-out topologies (cluster count), not only trials per topology, because the main uncertainty source is mapping/topology variability.
