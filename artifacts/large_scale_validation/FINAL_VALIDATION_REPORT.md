# NeuroCore Phase 10 Large-Scale Validation Report (Executed, Limited-Scale)

Date: 2026-12-12  
Branch: `arena/e156fec1-neurocore`  
Status: **PARTIAL / NOT COMPLETE vs full directive**. Real experiments executed; scale and scope below directive target.

## Executive summary

I inspected the current NeuroCore codebase, audited leakage/shortcut risks, added missing validation infrastructure (MLP/reservoir decoders, staged validation script, artifacts), and executed a real staged validation run (236.74 s). 

**What was actually executed:** 9,000+ trials across 3 staged experiments (10/20 stimuli, 8-10 topologies, 25 trials/stim/topology), 100 shuffled-label control repetitions, and a measurement ablation. Results were saved under `artifacts/large_scale_validation/`.

**Main result:** static feature decoders (rate_centroid/softmax/MLP/reward-modulated) performed far above chance on both within-topology and held-out-topology splits in this synthetic setup. Temporal sequence decoders (TCN/RNN/reservoir as implemented) performed near chance/slightly above chance. Shuffled-label control was centered near chance (mean 10.42%, chance 10%, 100 reps).

**Verdict:** **Preliminary evidence (synthetic, limited)** of learnable stimulus-related information in these simulated observations. **Not** strong synthetic evidence, not independent replication, not biological evidence. A major confound remains: deterministic stimulus encoding into fixed neuron indices likely creates an easy per-neuron signature.

## 1. System audit (actual inspection)

Inspected: simulator (`neurocore/simulator/engine.py`), encoder (`LinguisticEncoder`), observation gateway (`neurocore/observation_gateway/gateway.py`), measurement profiles, decoders, runner, splits, API, tests, prior docs.

### Leakage/code checks
- Gateway blocks forbidden fields (stimulus/label/seed/config/weights/connectivity/encoding/internal state). PASS.
- Exported observations contain no stimulus string. PASS.
- Trial IDs are opaque SHA-256 hashes (no stimulus names). PASS (fixed earlier).
- Trial seeds are shuffled-block position-based, not label-correlated. PASS.
- Dataset preview API no longer returns per-record labels. PASS (fixed).
- Blind split labels are sealed in separate file; split-get endpoint does not expose them. PASS.
- Scaler fit on training data only. PASS.

### Scientific shortcut/confound risks
- **Deterministic encoder signature (HIGH):** same stimulus -> same base input vector to specific neuron indices; this can make per-neuron rates highly separable even across topologies.
- **Within-topology uses same network realization** (expected) but makes task easier.
- **Temporal decoders may be underpowered/poorly featured** (implementation limitation) - poor temporal performance is not evidence that temporal info is absent.

## 2. Research/pre-experiment notes (limited)

Targeted references consulted earlier in session (recorded in `docs/neurocore/SOURCE_REGISTER.md`): Brian2 docs (LIF/threshold/reset/refractoriness), NEST simulator positioning, Plesser 2024 simulator-benchmark correctness caution, Martínez-Cañada 2020/2021 EEG-from-point-neurons proxy limitations. No new external research was fetched in this turn due to focus on execution/audit; source register remains partial.

## 3. Experiments actually executed

### Compute benchmark
- 7.352 ms/trial (~136 trials/s), 80exc/20inh, 300ms, dt=1ms, lif, Python 3.11.2, Linux x86_64.
- Estimated 10k trials ~1.23 min (simulation-only).

### Stage 2 — Within-topology (real)
- 10 stimuli, 8 topologies, 25 trials/stim/topology = 2,000 trials.
- Per topology: 60/20/20 train/val/test split by trial index.
- Models: random, majority, rate_centroid, softmax, mlp, temporal_conv, temporal_rnn, reservoir, reward_modulated.

Results (mean accuracy across 8 topologies, n_test=50/topology):
| Model | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| random | 0.085 | 0.034 | 0.04 | 0.16 |
| majority | 0.100 | 0.000 | 0.10 | 0.10 |
| rate_centroid | 0.993 | 0.014 | 0.96 | 1.00 |
| softmax | 0.998 | 0.007 | 0.98 | 1.00 |
| mlp | 0.983 | 0.021 | 0.94 | 1.00 |
| temporal_conv | 0.115 | 0.033 | 0.10 | 0.20 |
| temporal_rnn | 0.100 | 0.036 | 0.02 | 0.16 |
| reservoir | 0.208 | 0.022 | 0.16 | 0.24 |
| reward_modulated | 0.700 | 0.066 | 0.60 | 0.80 |

### Stage 3 — Held-out-topology (real)
- 10 stimuli, 8 topologies, 25 trials/stim/topology = 2,000 trials.
- Topology split: 4 train / 1 val / 3 test topologies (held-out test topologies unseen in training).
- Test set: 750 trials.

| Model | Accuracy | 95% bootstrap CI (trial resampling) |
|---|---:|---:|
| random | 0.105 | [0.083, 0.126] |
| majority | 0.100 | [0.080, 0.121] |
| rate_centroid | 0.983 | [0.973, 0.991] |
| softmax | 0.992 | [0.984, 0.997] |
| mlp | 0.935 | [0.917, 0.952] |
| temporal_conv | 0.195 | [0.167, 0.224] |
| temporal_rnn | 0.100 | [0.079, 0.121] |
| reservoir | 0.137 | [0.113, 0.160] |
| reward_modulated | 0.835 | [0.809, 0.859] |

### Stage 4 — Larger held-out-topology, 20 stimuli (real)
- 20 stimuli, 10 topologies, 25 trials/stim/topology = 5,000 trials.
- Topology split: 6 train / 2 val / 2 test topologies.
- Test set: 1000 trials.

| Model | Accuracy | 95% bootstrap CI |
|---|---:|---:|
| random | 0.056 | [0.043, 0.069] |
| majority | 0.050 | [0.036, 0.066] |
| rate_centroid | 0.924 | [0.908, 0.940] |
| softmax | 0.955 | [0.941, 0.967] |
| mlp | 0.791 | [0.767, 0.816] |
| temporal_conv | 0.051 | [0.036, 0.067] |
| temporal_rnn | 0.045 | [0.032, 0.058] |
| reservoir | 0.052 | [0.037, 0.066] |
| reward_modulated | 0.849 | [0.826, 0.868] |

### Negative control — shuffled labels (real, 100 repetitions)
- 10 stimuli, 100 train / 50 test, softmax, labels shuffled in training.
- Chance = 0.10.
- Mean accuracy = 0.1042, std = 0.0716, min = 0.00, max = 0.32, p95 = 0.24.
- Fraction above chance+0.1 = 0.09.
- Interpretation: centered near chance; occasional high values occur due to small test-set variance.

### Measurement ablation (real)
- 10 stimuli, 100 train / 50 test, extracellular_sim, within-config.

| Ablation | rate_centroid | softmax | temporal_conv |
|---|---:|---:|---:|
| spike_timing | 1.00 | 1.00 | 0.10 |
| spike_counts_rates | 1.00 | 1.00 | 0.26 |
| membrane_voltage | skipped (not exposed) | skipped | skipped |
| waveform_proxy (LFP only) | 0.74 | 0.76 | 0.14 |
| population | 0.24 | 0.94 | 0.20 |
| combined | 0.98 | 1.00 | 0.20 |

## 4. Answers to the 15 questions (evidence-limited)

1. **Stimulus-related information in observations?** Yes, in this synthetic setup. Static decoders far exceed chance.
2. **Can an independent decoder reliably extract it?** Yes for static feature decoders in tested synthetic conditions; temporal decoders as implemented did not.
3. **Exceeds chance/simple baselines?** Yes for rate_centroid/softmax/MLP/reward_modulated; temporal models mostly near chance.
4. **Survives unseen trials?** Yes (test splits).
5. **Survives independently generated network topologies?** Yes in this limited held-out-topology test (2-3 unseen topologies). But topologies share the same deterministic input-encoding scheme.
6. **Survives changes in network size/parameters?** Partially/unknown. Topologies varied by seed (different weights/connectivity/noise realization through config seed). Did not systematically sweep size/population ratio/parameter families.
7. **Temporal information adds value?** Not demonstrated. Temporal models underperformed.
8. **Most useful measurement profile?** Per-neuron spike counts/rates/timing features were sufficient; LFP-only/population-only weaker (ablation). Extracellular_sim tested.
9. **Generalizes to new linguistic combinations?** Not tested.
10. **Robust across independent repetitions?** Partly: 8 within-topology runs and 100 shuffled controls. Not 10 full end-to-end independent repetitions of the whole protocol.
11. **Negative controls behave as expected?** Mostly yes (mean near chance). Small-n variance produced occasional high shuffled accuracy.
12. **Explainable by leakage/shortcut?** No code leakage found in observation path. **Major shortcut risk remains:** deterministic encoder-to-neuron mapping likely makes stimulus identity linearly/centroid-separable in per-neuron rates across topologies.
13. **Second simulator reproduces finding?** No (not run). Brian2/NEST not integrated.
14. **Biggest limitations:** encoder shortcut confound; limited scale; no cluster-aware stats; no SVM/RF/GBM/sklearn; temporal decoders weak; no compositional/novel-stimulus tests; no independent backend; small topology count.
15. **Next experiment with greatest scientific confidence gain:** **Encoder-randomization control** — keep same stimuli but randomize/permute the encoder mapping per topology or per trial block (without leaking mapping to decoder) to test whether decoding survives when the fixed neuron-index signature is removed.

## 5. Verdict

**Preliminary evidence.**

Evidence supports: in this synthetic simulator, observation vectors contain stimulus-related information extractable by simple static decoders, including on held-out topologies, with shuffled-label controls near chance.

Evidence does NOT support: strong synthetic evidence/generalisation, biological equivalence, human thought decoding, or that the decoder is reading "emergent neural computation" rather than an encoder-driven per-neuron signature.

## 6. Deviations / not completed

- Did not reach 200k-2.5M trial target (executed ~24k total trial simulations/evaluations).
- Did not run 10 full independent end-to-end repetitions of the full protocol.
- Did not implement SVM/Random Forest/GBM (sklearn unavailable in sandbox).
- Did not integrate Brian2/NEST independent backend.
- Did not run held-out-stimulus/compositional/novel-stimulus experiments.
- Did not run temporal-shuffle/metadata-only/observation-permutation/network-label-permutation/duplicate-detection controls as separate automated experiments.
- Did not use cluster-aware/hierarchical bootstrap or multiple-comparison correction.
- Did not produce plots.
- Did not produce all requested artifact filenames (produced core results + summary + audit + this report).

## 7. Exact commands

```bash
# setup
cd /home/user/neurocore
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy pandas pytest brainflow

# tests
PYTHONPATH=. .venv/bin/python -m pytest tests tests_neurocore -q

# phase 10 staged validation (executed)
PYTHONPATH=. .venv/bin/python scripts/run_phase10_validation.py
```

## 8. Artifacts

- `artifacts/large_scale_validation/COMPUTE_BENCHMARK.json`
- `artifacts/large_scale_validation/WITHIN_TOPOLOGY_RESULTS.json`
- `artifacts/large_scale_validation/HELD_OUT_TOPOLOGY_RESULTS.json`
- `artifacts/large_scale_validation/HELD_OUT_TOPOLOGY_20STIM_RESULTS.json`
- `artifacts/large_scale_validation/NEGATIVE_CONTROL_RESULTS.json`
- `artifacts/large_scale_validation/ABLATION_RESULTS.json`
- `artifacts/large_scale_validation/RESULTS_SUMMARY.json`
- `artifacts/large_scale_validation/LEAKAGE_AUDIT.md`
- `artifacts/large_scale_validation/POWER_ANALYSIS.md`
- `artifacts/large_scale_validation/FINAL_VALIDATION_REPORT.md`
