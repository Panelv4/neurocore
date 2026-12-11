# SCIENTIFIC_REQUIREMENTS.md

## Neural Signal Catcher (NSC) 0.1.0

**Date:** 2026-12-11

This document defines the scientific scope, claims boundaries, and data-handling requirements for NSC 0.1. It is a guardrail against over-claiming.

---

## 1. Scientific objective (v0.1)

NSC 0.1 is a **software foundation** for EEG-oriented signal acquisition, visualization, processing, feature extraction, experiment annotation, and reproducible data management.

NSC 0.1 is **not** a brain-reading system. It does not decode unrestricted thoughts, emotions, memories, or intentions.

Long-term research directions (not v0.1 claims):
- Relationships between electrical neural activity and cognitive processes.
- Internal speech/language correlates.
- Emotional/cognitive state correlates.
- Memory formation/recall correlates.

These are research questions requiring controlled experiments, validated hardware, appropriate ethics, and statistical evidence. NSC 0.1 only prepares a data-handling foundation.

---

## 2. Claims boundaries (mandatory)

### Allowed in v0.1
- "Synthetic signal generated for software testing."
- "BrainFlow Synthetic Board acquisition session recorded."
- "Band-pass/notch/baseline/PSD computed with documented parameters."
- "Feature X computed from channel Y over window Z."
- "Classifier trained on labeled synthetic/public dataset; metrics reported on held-out test set."
- "Signal quality indicator suggests possible clipping/flatline/noise (heuristic)."

### Not allowed in v0.1
- "This signal proves the user is thinking X."
- "This feature means the user is happy/sad/lying/remembering."
- "EEG directly reveals individual neuron firing."
- "Model decodes unrestricted thoughts."
- Any medical diagnosis claim.

### Labeling rule
Every dataset/session must carry a `data_origin` field:
- `synthetic_brainflow` — data produced by BrainFlow Synthetic Board.
- `synthetic_nsc` — data produced by NSC's built-in synthetic generator (fallback, clearly labeled).
- `imported_file` — data loaded from a file; provenance recorded.
- `real_device` — reserved for future supervised acquisition; not used in v0.1.

The UI and exports must display this label.

---

## 3. Signal integrity requirements

1. **Raw data is immutable after capture/import.** Preprocessing produces new derived arrays/files; raw samples are never overwritten.
2. **Timestamps preserved.** Original timestamps are stored; any resampling/windowing records parameters.
3. **Sampling frequency recorded** in session metadata and exports.
4. **Channel metadata recorded** (name, index/row, type, units where known).
5. **Processing history recorded** (operation, parameters, timestamp, software version).
6. **Markers/events preserved** as separate records with timestamps/sample indices.
7. **Missing/unknown metadata** is stored as `unknown`/`null`, never guessed.
8. **Synthetic vs measured** is always explicit.

---

## 4. Acquisition requirements (v0.1)

- Primary source: BrainFlow Synthetic Board (verified on Linux/Python in this session).
- Fallback source: NSC built-in synthetic generator (deterministic/noise+sine components), clearly labeled `synthetic_nsc`.
- Configurable: selected channels (subset), window length, display update rate.
- Sampling rate is determined by the selected source/board metadata; NSC does not pretend to set arbitrary hardware sampling rates on Synthetic Board.
- Lifecycle states: `idle`, `starting`, `running`, `stopping`, `stopped`, `error`.
- Pause/resume: supported for NSC-managed acquisition loop when the underlying source supports continuous streaming semantics; state is explicit.
- Buffer: bounded ring buffer for live view; full session recording stored to disk.

---

## 5. Processing requirements (v0.1)

Implemented only with documented/verified algorithms (BrainFlow DataFilter / NumPy where mathematically explicit):

| Operation | Purpose | Parameters recorded | Notes |
|---|---|---|---|
| Detrend (constant/linear) | Remove DC/linear drift | method | Applied per channel |
| Band-pass filter | Isolate frequency band | low, high, order, filter type, sampling rate | Butterworth zero-phase preferred for offline analysis |
| Notch / environmental noise removal | Reduce 50/60 Hz line noise | target (50/60/50&60), sampling rate | Only when appropriate |
| PSD (Welch) | Frequency-domain power distribution | nfft, overlap, window | Minimum sample constraints apply (BrainFlow) |
| Band power | Power in named bands | band edges, method | Use BrainFlow settings/constraints; report edge-margin limitations |
| Baseline correction | Segment baseline normalization | baseline window | Explicitly defined |

All outputs are "derived signals/features" linked to source raw data.

---

## 6. Feature requirements (v0.1)

Numerical features only (no psychological labels):

| Feature | Definition | Units/scale |
|---|---|---|
| Mean | Arithmetic mean over window | signal units (uV for EXG where known) |
| Variance | Population/ sample variance (declared) | units^2 |
| Std dev | sqrt(variance) | units |
| RMS | sqrt(mean(x^2)) | units |
| Peak-to-peak | max-min | units |
| Signal power (time-domain) | mean(x^2) | units^2 |
| Band power (delta/theta/alpha/beta/gamma) | Integrated PSD power over band | units^2/Hz integrated per method; report method |
| Relative band power | band / total selected bands | ratio (0-1) |
| Spectral entropy | Normalized Shannon entropy of PSD bins | bits or normalized (declared) |

Every feature record includes: session id, channel, window start/end, sampling rate, parameters, code version.

---

## 7. Experiment/session requirements (v0.1)

Each session/experiment record includes:
- `experiment_id` (UUID)
- `created_at` / `ended_at` (ISO 8601 UTC)
- `operator_label` (default "project_owner")
- `participant_pseudonym` (default pseudonym; no real identity required)
- `source_type` (`brainflow_synthetic`, `nsc_synthetic`, `imported`)
- `board_id` / board name (if BrainFlow)
- `sampling_rate_hz`
- `channel_config` (names, rows, types, units)
- `task_description`
- `notes`
- `markers` (timestamp/sample, label, value)
- `data_quality` (simple indicators: dropped samples count if known, clipping/flatline flags)
- `software_version` / `schema_version`

No unsupervised human recording workflow is implemented.

---

## 8. ML foundation requirements (v0.1)

- Purpose: demonstrate reproducible feature-based classification pipeline on **synthetic or documented public data only**.
- No claim of real cognitive-state decoding.
- Required safeguards:
  - deterministic/random-seed control
  - train/test split (stratified where applicable)
  - no feature fitting on test data
  - baseline model (e.g. logistic regression / majority baseline)
  - metrics: accuracy, precision, recall, F1, confusion matrix
  - dataset/model metadata stored (version, parameters, label definition)
- Labels for synthetic demo must be explicitly described as synthetic/experimental labels (e.g. "simulated_high_alpha" vs "simulated_low_alpha"), not human mental states.

---

## 9. Privacy & safety requirements

- Local-first storage only. No automatic upload.
- No hidden recording.
- No unnecessary personal data. Participant uses pseudonym.
- No medical diagnosis.
- No improvised human-connected recording circuits.
- Real human EEG is out of scope for v0.1 and requires qualified supervision, proper equipment, informed consent, and ethics review.

---

## 10. Reproducibility checklist

- [ ] Raw data preserved.
- [ ] Metadata includes sampling rate, channels, source, timestamps.
- [ ] Processing parameters stored.
- [ ] Feature parameters/windowing stored.
- [ ] Random seeds recorded for ML.
- [ ] Software version recorded.
- [ ] Export contains enough metadata to interpret values.
- [ ] Tests cover core calculations.