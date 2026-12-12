from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import json
import time
import uuid

import numpy as np

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation
from neurocore.storage.dataset_store import canonical_json_bytes, sha256_json, _json_default


SPLIT_SCHEMA_VERSION = "1.0"


def _opaque_trial_id(prefix: str, split: str, index: int, seed: int) -> str:
    # Opaque ID: does not encode stimulus label.
    raw = f"{prefix}|{split}|{index}|{seed}"
    return f"{prefix}_{sha256_json(raw)[:12]}"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def generate_split_artifacts(
    config: NetworkConfig,
    stimuli: List[str],
    modality: str,
    *,
    n_train_per_class: int,
    n_val_per_class: int,
    n_test_per_class: int,
    seed: int = 42,
    split_id: Optional[str] = None,
    evaluation_mode: str = "within_config",
    held_out_config: Optional[NetworkConfig] = None,
) -> Dict[str, Any]:
    """Generate explicit train/validation/blind-test split artifacts.

    Blind test labels are stored separately from blind test observations.
    Trial IDs are opaque (no stimulus name leakage).
    """
    if len(stimuli) < 2:
        raise ValueError("At least 2 stimuli required")
    if evaluation_mode not in ("within_config", "held_out_config"):
        raise ValueError("evaluation_mode must be within_config or held_out_config")

    stimuli = [str(s).strip().lower() for s in stimuli if str(s).strip()]
    split_id = split_id or f"split_{uuid.uuid4().hex[:12]}"
    rng = np.random.default_rng(seed)

    def make_block(sim: Simulator, split_name: str, n_per_class: int, seed_base: int) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        observations: List[Dict[str, Any]] = []
        labels: List[str] = []
        trial_ids: List[str] = []
        plan: List[Tuple[str, int]] = []
        for stim in stimuli:
            for rep in range(n_per_class):
                plan.append((stim, rep))
        rng.shuffle(plan)
        for i, (stim, rep) in enumerate(plan):
            trial_id = _opaque_trial_id(split_id, split_name, i, seed_base + rep)
            trial = sim.run_trial(stimulus=stim, trial_id=trial_id, trial_seed=seed_base + rep * 100 + i)
            obs = export_observation(trial, modality=modality)
            # Ensure observation trial_id is opaque and does not contain label
            obs["trial_id"] = trial_id
            observations.append(obs)
            labels.append(stim)
            trial_ids.append(trial_id)
        return observations, labels, trial_ids

    train_sim = Simulator(config)
    train_obs, train_y, train_ids = make_block(train_sim, "train", n_train_per_class, seed + 1000)
    val_obs, val_y, val_ids = make_block(train_sim, "validation", n_val_per_class, seed + 5000)

    if evaluation_mode == "held_out_config":
        test_cfg = held_out_config or config  # caller should pass explicit held_out
        test_sim = Simulator(test_cfg)
        test_seed_base = seed + 9000
    else:
        test_cfg = config
        test_sim = train_sim
        test_seed_base = seed + 9000
    test_obs, test_y, test_ids = make_block(test_sim, "blind_test", n_test_per_class, test_seed_base)

    manifest = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "split_id": split_id,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "modality": modality,
        "stimuli": stimuli,
        "seed": seed,
        "evaluation_mode": evaluation_mode,
        "config": config.to_dict(),
        "test_config": test_cfg.to_dict(),
        "counts": {
            "train": len(train_y),
            "validation": len(val_y),
            "blind_test": len(test_y),
            "n_train_per_class": n_train_per_class,
            "n_val_per_class": n_val_per_class,
            "n_test_per_class": n_test_per_class,
        },
        "notes": [
            "Blind test labels are stored separately from blind test observations.",
            "Observation trial_ids are opaque and do not encode stimulus labels.",
            "Decoder must not be given blind_test_labels.sealed.json before prediction submission.",
        ],
    }

    train = {"split": "train", "split_id": split_id, "observations": train_obs, "labels": train_y, "trial_ids": train_ids}
    validation = {"split": "validation", "split_id": split_id, "observations": val_obs, "labels": val_y, "trial_ids": val_ids}
    blind_public = {"split": "blind_test", "split_id": split_id, "observations": test_obs, "trial_ids": test_ids}
    # No observations in sealed labels file to keep it minimal; controller uses it for scoring.
    blind_sealed = {
        "split": "blind_test_labels",
        "split_id": split_id,
        "sealed": True,
        "labels": test_y,
        "trial_ids": test_ids,
        "notice": "Controller-only ground truth. Do not expose to decoder before prediction submission.",
    }

    integrity = {
        "manifest_hash": sha256_json(manifest),
        "train_hash": sha256_json(train),
        "validation_hash": sha256_json(validation),
        "blind_test_observations_hash": sha256_json(blind_public),
        "blind_test_labels_hash": sha256_json(blind_sealed),
    }

    return {
        "manifest": manifest,
        "train": train,
        "validation": validation,
        "blind_test_public": blind_public,
        "blind_test_sealed": blind_sealed,
        "integrity": integrity,
    }


def save_split_artifacts(root: Path, bundle: Dict[str, Any]) -> Dict[str, Any]:
    root = Path(root)
    split_id = bundle["manifest"]["split_id"]
    split_dir = root / "splits" / split_id
    split_dir.mkdir(parents=True, exist_ok=False)
    files = {
        "manifest": split_dir / "manifest.json",
        "train": split_dir / "train.json",
        "validation": split_dir / "validation.json",
        "blind_test_observations": split_dir / "blind_test_observations.json",
        "blind_test_labels_sealed": split_dir / "blind_test_labels.sealed.json",
        "integrity": split_dir / "integrity.json",
    }
    _write_json(files["manifest"], bundle["manifest"])
    _write_json(files["train"], bundle["train"])
    _write_json(files["validation"], bundle["validation"])
    _write_json(files["blind_test_observations"], bundle["blind_test_public"])
    _write_json(files["blind_test_labels_sealed"], bundle["blind_test_sealed"])
    _write_json(files["integrity"], bundle["integrity"])
    return {"split_id": split_id, "dir": str(split_dir), "files": {k: str(v) for k, v in files.items()}, "integrity": bundle["integrity"]}


def load_split_manifest(root: Path, split_id: str) -> Dict[str, Any]:
    return _read_json(Path(root) / "splits" / split_id / "manifest.json")


def load_split_for_decoder(root: Path, split_id: str) -> Dict[str, Any]:
    """Load only decoder-accessible parts (train/validation observations+labels, blind observations WITHOUT labels)."""
    split_dir = Path(root) / "splits" / split_id
    train = _read_json(split_dir / "train.json")
    validation = _read_json(split_dir / "validation.json")
    blind_public = _read_json(split_dir / "blind_test_observations.json")
    manifest = _read_json(split_dir / "manifest.json")
    # Defensive: strip any accidental labels from blind public
    blind_public = dict(blind_public)
    blind_public.pop("labels", None)
    return {"manifest": manifest, "train": train, "validation": validation, "blind_test_public": blind_public}


def load_blind_labels_controller_only(root: Path, split_id: str) -> Dict[str, Any]:
    """Controller-only loader. Must not be used by decoder code paths."""
    split_dir = Path(root) / "splits" / split_id
    return _read_json(split_dir / "blind_test_labels.sealed.json")


def score_blind_predictions(
    root: Path,
    split_id: str,
    predictions: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Score decoder predictions against sealed blind labels (controller-only reveal)."""
    sealed = load_blind_labels_controller_only(root, split_id)
    labels = sealed["labels"]
    trial_ids = sealed["trial_ids"]
    if len(predictions) != len(labels):
        raise ValueError(f"Prediction count {len(predictions)} does not match blind test size {len(labels)}")
    # Map predictions by trial_id
    pred_by_id: Dict[str, str] = {}
    for p in predictions:
        tid = str(p.get("trial_id"))
        pred_by_id[tid] = str(p.get("predicted_label"))
    y_pred = []
    missing = []
    for tid in trial_ids:
        if tid not in pred_by_id:
            missing.append(tid)
            y_pred.append("__missing__")
        else:
            y_pred.append(pred_by_id[tid])
    if missing:
        raise ValueError(f"Missing predictions for trial_ids: {missing[:5]}")
    from neurocore.evaluation.metrics import classification_metrics_with_ci
    manifest = load_split_manifest(root, split_id)
    metrics = classification_metrics_with_ci(labels, y_pred, manifest["stimuli"], n_boot=1000, confidence=0.95, seed=0)
    return {
        "split_id": split_id,
        "n": len(labels),
        "metrics": metrics,
        "revealed_after_submission": True,
        "note": "Blind labels were loaded only for scoring after prediction submission.",
    }
