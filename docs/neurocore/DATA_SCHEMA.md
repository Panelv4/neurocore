# NeuroCore Data Schema

Date: 2026-12-11  
Format: JSON files (prototype)

## 1. Experiment report (`neurocore_data/experiments/<experiment_id>.json`)

```json
{
  "experiment_id": "exp_...",
  "status": "ok",
  "created_at_unix": 0.0,
  "saved_at_utc": "YYYY-MM-DDTHH:MM:SSZ",
  "config": { "NetworkConfig fields..." },
  "test_config": { "NetworkConfig fields..." },
  "evaluation_mode": "within_config|held_out_config",
  "modality": "extracellular_sim|intracellular_sim|lfp_like",
  "stimuli": ["cat", "dog"],
  "repeats_train": 8,
  "repeats_test": 4,
  "n_train": 16,
  "n_test": 8,
  "elapsed_seconds": 0.0,
  "results": {
    "model_name": {
      "accuracy": 0.0,
      "precision_macro": 0.0,
      "recall_macro": 0.0,
      "f1_macro": 0.0,
      "confusion_matrix": [[0]],
      "labels": ["cat", "dog"],
      "support": {"cat": 0, "dog": 0},
      "predictions": ["...optional, removed in compact API response..."]
    }
  },
  "trial_records": [
    {
      "trial_id": "ds_...",
      "split": "train|test",
      "stimulus_label": "cat",
      "trial_seed": 123,
      "config_seed": 42,
      "n_spikes_total": 0,
      "mean_rate_hz": 0.0
    }
  ],
  "notes": ["..."]
}
```

### Notes
- `stimulus_label` appears in experiment records because the controller owns ground truth; it must not appear in decoder observation payloads.
- API response may omit large per-prediction arrays for compactness.

## 2. Observation payload (gateway -> decoder)

Produced by `neurocore.observation_gateway.gateway.export_observation()`.

Required common fields:
- `trial_id` (opaque ID)
- `modality`
- `dt_ms`, `duration_ms`, `n_neurons`, `neuron_types`
- `measurement_profile` (profile metadata)
- measurement arrays selected by modality (e.g. `spike_counts`, `mean_firing_rate_hz`, `population_rate_hz`, `lfp_proxy_mv`, optionally `membrane_mv`, `synaptic_input_nA`)

Forbidden fields (must never be present): `stimulus`, `stimulus_label`, `label`, `trial_seed`, `seed`, `config`, `weights`, `synapses`, `connectivity`, `graph`, `encoding`, `input_vector`, `input_text`.

## 3. Dataset file (`neurocore_data/datasets/<dataset_id>.json`)

```json
{
  "dataset_id": "ds_...",
  "saved_at_utc": "YYYY-MM-DDTHH:MM:SSZ",
  "manifest": {
    "schema_version": "1.0",
    "type": "neurocore_observation_dataset",
    "stimuli": ["..."],
    "modality": "...",
    "repeats": 0,
    "seed": 0,
    "config": {"..."},
    "created_at_unix": 0.0,
    "note": "..."
  },
  "n_records": 0,
  "labels": ["..."],
  "observations": [{"...gateway observation..." }],
  "integrity": {
    "algorithm": "sha256",
    "manifest_hash": "...",
    "labels_hash": "...",
    "observations_hash": "...",
    "payload_hash": "..."
  }
}
```

Integrity verification recomputes SHA-256 over canonical JSON of `manifest`, `labels`, `observations`.

## 4. Config record (`neurocore_data/configs/<name>.json`)

```json
{
  "name": "...",
  "saved_at_utc": "...",
  "config": {"..."},
  "config_hash": "...",
  "version": 1,
  "previous_hash": "..."
}
```

## 5. Versioning / immutability rules

- Dataset IDs are stable; import does not silently overwrite different content (it creates a suffixed ID).
- Config records increment version when name already exists.
- Experiment reports are saved as JSON files by ID.
- Integrity hashes detect tampering (tested).
