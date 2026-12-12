# Power / Scale Analysis (Phase 10)

## Target (directive)
- Preferred: 20-50 stimuli, 20-50 topologies, 500-1000 trials/stim/topology (200k-2.5M trials).
- Minimum: 20 stimuli, 20 topologies, 500 trials/stim/topology (200k trials).
- 100 shuffled-label repetitions; >=10 independent end-to-end repetitions.

## Benchmark (measured)
- Config: 80 exc / 20 inh, 300ms, dt=1ms, lif.
- Measured: 7.352 ms/trial (~136 trials/s) on Linux-6.1.158 x86_64, Python 3.11.2.
- Estimated simulation-only: 10k trials ~1.23 min; 100k trials ~0.20 h; 200k trials ~0.41 h.

## Feasibility in this sandbox turn
- Simulation-only 200k trials is computationally plausible (~24 min) but full pipeline (multi-decoder training, bootstraps, ablations, 100 controls, 10 repetitions, storage) is not practical in one interactive turn.
- Memory risk: storing all observations in Python objects for 200k+ trials is high.
- No sklearn/torch/GPU; some requested decoders unavailable.

## Actual achieved scale (executed)
- Stage 2 within-topology: 10 stimuli x 8 topologies x 25 trials/stim/topology = **2,000 trials**.
- Stage 3 held-out-topology: 10 stimuli x 8 topologies x 25 trials/stim/topology = **2,000 trials** (4 train / 1 val / 3 test topologies; 750 test trials).
- Stage 4 held-out-topology: 20 stimuli x 10 topologies x 25 trials/stim/topology = **5,000 trials** (6 train / 2 val / 2 test topologies; 1000 test trials).
- Shuffled-label control: **100 repetitions** (10 stimuli, 100 train / 50 test per repetition).
- Ablation: 10 stimuli, 100 train / 50 test (extracellular_sim).
- Total simulation-bearing runs: ~9,000+ trials + 15,000 control trials = ~24,000 trial evaluations/simulations (approx; some reused).
- Wall-clock: **236.74 s** for the scripted validation run.

## Statistical power note (approximate)
For a 10-class problem (chance 0.1), detecting accuracy 0.2 vs 0.1 with n=750 test trials gives rough power >90% by normal approximation; CIs are narrow enough to separate strong static decoders from chance. For 20-class (chance 0.05), n=1000 gives similar detectability for moderate effects. However, trials within a topology are correlated (same network realization), so effective sample size is smaller than raw trial count; cluster-aware bootstrap by topology was NOT performed (limitation).

## What would be needed for full target
- Resumable batched dataset generation to disk (streaming, not all in RAM).
- Cluster-aware/bootstrap by topology and by trial.
- Parallel workers / longer execution budget.
- 10+ full end-to-end repetitions and 200k+ trials.
- Formal pre-registered effect size and correction for multiple comparisons.
