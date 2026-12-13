# Phase 14 — Complete-Sentence Test (Synthetic Simulator)

## Scope
- Tests **complete sentences** (not single words) through the existing synthetic LIF spiking simulator.
- Adds brain-testing-style timing/signal parameters (dt/sample rate/epochs/baseline/stimulus/response windows/latency/LFP proxy/band power/SNR-like).
- Adds a live 3D brain visualization dashboard (procedural brain-like mesh) and full impulse/response graphs.
- **Boundary:** synthetic simulation only. Not real EEG, not real brain recording, not mind-reading, not clinical/diagnostic.

## Stimulus sets (complete sentences)
- **S_sent_simple_4w** (10): "the cat is sleeping", "the dog is running", ...
- **S_sent_descriptive_5w** (10): "the small cat sleeps quietly", ...
- **S_sent_order_control** (10, same words, different order): "birds chase small cats quickly", "cats chase small birds quickly", ... (coarse/charfreq input stats are chance by construction; full_order differs)

## Conditions
- **C_topology_randomized**: per-topology random stimulus→neuron mapping (tests topology-invariant/population-invariant readout).
- **A_fixed_global (reference)**: fixed global mapping (shortcut/reference ceiling).
- **Shuffled-label control**: destroys label structure (should fall to chance).

## Brain-testing parameters (synthetic template)
| Parameter | Value |
|---|---|
| Model | LIF spiking network (synthetic) |
| Neurons | 80 excitatory / 20 inhibitory (100 total) |
| Sampling dt / rate | 1.0 ms / 1000 Hz (Nyquist 500 Hz) |
| Trial duration / epoch | 500 ms (0–500 ms) |
| Baseline window | 0–50 ms |
| Stimulus onset / encoding | onset 50 ms; 20 ms pulse per character + 15 ms gap (sentence encoded as character-pulse sequence) |
| Response window | 50–350 ms |
| LFP proxy | mean membrane-potential proxy (mV, synthetic; not EEG reference) |
| Peak latency | population-rate peak latency after baseline (ms) |
| SNR-like | (response mean - baseline mean) / baseline std |
| Band power (synthetic) | FFT relative power: delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, gamma 30–80 Hz |
| Baseline correction | baseline mean (0–50 ms) used for latency/SNR reference |
| Artifact rejection | none (deterministic synthetic sim) |
| Features | population-invariant full / total-activity / distribution-shape / temporal-summary; neuron-index reference |

*Real-EEG mapping note:* for real brain testing, map these to sampling rate, montage/reference, epoching, stimulus markers, filters, artifact rejection (EOG/EMG/line noise), ERP/oscillatory measures. This run does not provide real EEG.

## Scale
- 6 runs × 6 topologies per run (4 train / 1 val / 1 held-out test) × 10 sentences × 12 trials = 4,320 trials per combo.
- 4 combos + 100-rep shuffled-label control = 17,400 trial evaluations recorded in status (4,320×4 + 120 control trials).
- Elapsed: 241.4 s.

## Held-out results (mean ± std across 6 runs; chance = 0.10)

| Set / Condition | Pop-inv full | Neuron-index | Total activity | Distrib shape | Temporal summary | Input-stats coarse/charfreq/full |
|---|---:|---:|---:|---:|---:|---:|
| S_sent_simple_4w / C_topo_rand | 0.415 ± 0.130 | 0.158 ± 0.119 | 0.129 | 0.182 | 0.482 | 0.9 / 1.0 / 1.0 |
| S_sent_descriptive_5w / C_topo_rand | 0.601 ± 0.101 | 0.190 ± 0.063 | 0.126 | 0.161 | 0.732 | 1.0 / 1.0 / 1.0 |
| S_sent_order_control / C_topo_rand | 0.649 ± 0.143 | 0.257 ± 0.100 | 0.107 | 0.135 | 0.822 | 0.1 / 0.1 / 1.0 |
| S_sent_order_control / A_fixed_global (ref) | 0.908 ± 0.047 | 1.000 ± 0.000 | 0.486 | 0.553 | 0.892 | 0.1 / 0.1 / 1.0 |
| Shuffled-label control (order C pop-inv) | 0.090 ± 0.058 | - | - | - | - | chance 0.10 |

## Honest readout
- **Neuron-index is a mapping shortcut:** 1.0 under fixed mapping, collapses under topology randomization (0.16–0.26).
- **Order-control is the key logical sentence test:** coarse/charfreq input stats are chance (0.1), but the sentences differ by word order. Pop-inv C reaches 0.649 mean (above shuffle 0.09; per-run variable 0.417–0.808). The signal is carried by **temporal summary** (0.822), while total-activity (0.107) and distribution-shape (0.135) are near chance. This is consistent with order-sensitive temporal structure surviving into population dynamics in this synthetic setup.
- **Simple/descriptive sentence sets are confounded by input statistics** (coarse/charfreq/full 0.9–1.0 baselines) and should not be interpreted as brain-like sentence understanding.
- **Not robust/decisive:** n=6 runs, high variance on some combos, single simulator family (LIF), no real electrophysiology, no semantic comprehension claim. The full_order baseline is 1.0 for the order-control set by construction (order is present in stimulus) — the meaningful result is which *neural/population* feature families retain it under topology randomization.
- **No overclaim:** this does not demonstrate real-brain sentence decoding, mind reading, clinical applicability, or deployment readiness.

## Artifacts
- `scripts/run_phase14_sentence_live.py` — sentence test runner (live status + graphs).
- `web/phase13_dashboard/index.html` — 3D brain + live graphs dashboard.
- `web/phase13_dashboard/server.py` — local static/status server.
- `artifacts/phase13_live/status.json` — final live status/brain snapshot/graphs.
- `artifacts/phase13_live/PHASE14_SENTENCE_RESULTS.json` — summary results.
- `artifacts/phase13_live/PHASE14_SENTENCE_FULL_RESULTS.json` — full results.
- `artifacts/phase13_live/phase14_run.log` — run log.
