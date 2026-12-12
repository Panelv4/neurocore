# Leakage Audit (Phase 10)

Date: 2026-12-12
Scope: static audit + targeted runtime checks on current codebase (`neurocore/`).

## Checks performed

| Area | Check | Result | Action |
|---|---|---|---|
| Observation gateway | Forbidden fields (`stimulus`, `stimulus_label`, `label`, `trial_seed`, `config`, `weights`, connectivity, encoding, etc.) blocked by `export_observation()` | PASS (code + tests) | None |
| Observation payload content | Searched exported observation JSON for stimulus string | PASS (test `test_no_stimulus_name_in_observation_or_ids`) | None |
| Trial IDs | Dataset/split IDs must not encode stimulus label | PASS after fix | Replaced label-containing IDs with SHA-256 opaque IDs in runner/splits |
| Trial seeds / label correlation | Seeds are sequential by shuffled-block position, not by label | PASS (runtime check) | Documented; no label correlation observed |
| Dataset preview API | `/api/datasets/get` previously returned per-record labels preview | FIXED | Returns `label_counts` only; no per-record label list |
| Split blind-test API | `/api/splits/get` must not expose sealed labels | PASS | Returns decoder-safe preview only (`sealed_labels_included=false`) |
| Split artifacts | Blind labels stored separately from blind observations | PASS | `blind_test_observations.json` has no labels; `blind_test_labels.sealed.json` separate |
| Controller ground truth in simulate API | `/api/simulate` returns `controller_ground_truth` for UI display | KNOWN BOUNDARY | Explicitly labeled controller-only; not part of observation payload |
| Training/test split | Within-topology split by trial index; held-out-topology split by topology seed | PASS (structure) | No same-trial leakage; same-topology trials share network realization (expected for within-topology) |
| Scaler/preprocessing | Softmax/MLP scalers fit on training data only | PASS (code inspection) | None |
| Filenames | Split/dataset files named by opaque IDs/hashes | PASS | None |
| Logs | Server logs only method/path/status; no stimulus labels | PASS (code inspection) | None |

## Shortcut / confound risks (not code leaks, but scientific risks)

1. **Deterministic encoder signature (HIGH):** `LinguisticEncoder` maps characters to fixed neuron indices/pattern deterministically per stimulus (stable hash/char mapping). Same stimulus => same base input pattern. This creates a strong per-stimulus signature in per-neuron activity. High static-decoder accuracy may reflect this input signature rather than emergent dynamical computation.
2. **Same config => same network (EXPECTED):** Same seed builds identical weights/connectivity. Within-topology evaluation uses same network realization; this makes decoding easier.
3. **Per-neuron rate features expose input-location effects (HIGH):** Decoders receive per-neuron rates/counts (allowed by modality). Combined with deterministic encoding, this is a plausible shortcut.
4. **Small-n variance in negative controls (MEDIUM):** One shuffled-label run produced 0.556 accuracy (n=9 test). 100-repetition control centered near chance (mean 0.1042, chance 0.1) but max 0.32 observed.

## Fixes applied in this phase

- Opaque trial IDs in dataset generation and split artifacts.
- Removed per-record label preview from dataset-get API.
- Added sealed blind-label split artifacts and controller-only scoring.
- Added automated leakage/ID tests.

## Residual risks

- The deterministic encoder/input mapping is a scientific confound, not a patched bug. It requires an encoder-randomization/ablation experiment to quantify.
- Controller-facing reports intentionally contain labels (evaluation artifacts).
- No formal independent security audit of all export paths.
