from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def canonical_json_bytes(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(data: Any) -> str:
    return sha256_bytes(canonical_json_bytes(data))


class DatasetStore:
    """Versioned dataset/config storage with integrity hashes.

    This is a local JSON-file store (not a DB). It is intentionally simple and
    transparent for a research prototype. Large arrays are stored as JSON lists.
    """

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets_dir = self.root / "datasets"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.configs_dir = self.root / "configs"
        self.configs_dir.mkdir(parents=True, exist_ok=True)

    def save_config(self, name: str, config: Dict[str, Any]) -> Dict[str, Any]:
        record = {
            "name": name,
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": config,
            "config_hash": sha256_json(config),
            "version": 1,
        }
        path = self.configs_dir / f"{name}.json"
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                record["version"] = int(old.get("version", 1)) + 1
                record["previous_hash"] = old.get("config_hash")
            except Exception:
                record["version"] = 1
        path.write_text(json.dumps(record, indent=2, default=_json_default), encoding="utf-8")
        return record

    def list_configs(self) -> List[Dict[str, Any]]:
        out = []
        for p in sorted(self.configs_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({"name": d.get("name", p.stem), "version": d.get("version"), "config_hash": d.get("config_hash"), "saved_at_utc": d.get("saved_at_utc")})
            except Exception:
                out.append({"name": p.stem, "error": "unreadable"})
        return out

    def save_dataset(self, manifest: Dict[str, Any], observations: List[Dict[str, Any]], labels: List[str], name: Optional[str] = None) -> Dict[str, Any]:
        dataset_id = name or manifest.get("dataset_id") or f"ds_{sha256_json({'m':manifest,'n':len(labels),'t':time.time()})[:12]}"
        payload = {
            "dataset_id": dataset_id,
            "saved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "manifest": manifest,
            "n_records": len(labels),
            "labels": labels,
            "observations": observations,
        }
        payload["integrity"] = {
            "algorithm": "sha256",
            "manifest_hash": sha256_json(manifest),
            "labels_hash": sha256_json(labels),
            "observations_hash": sha256_json(observations),
            "payload_hash": sha256_json({"manifest": manifest, "labels": labels, "observations": observations}),
        }
        path = self.datasets_dir / f"{dataset_id}.json"
        path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
        return {"dataset_id": dataset_id, "path": str(path), "integrity": payload["integrity"], "n_records": len(labels)}

    def load_dataset(self, dataset_id: str, verify: bool = True) -> Dict[str, Any]:
        path = self.datasets_dir / f"{dataset_id}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if verify:
            self.verify_dataset(data)
        return data

    def verify_dataset(self, data: Dict[str, Any]) -> Dict[str, Any]:
        integrity = data.get("integrity") or {}
        expected = integrity.get("payload_hash")
        actual = sha256_json({"manifest": data.get("manifest"), "labels": data.get("labels"), "observations": data.get("observations")})
        ok = (expected == actual) if expected else False
        return {
            "ok": ok,
            "expected_payload_hash": expected,
            "actual_payload_hash": actual,
            "manifest_hash_ok": integrity.get("manifest_hash") == sha256_json(data.get("manifest")),
            "labels_hash_ok": integrity.get("labels_hash") == sha256_json(data.get("labels")),
            "observations_hash_ok": integrity.get("observations_hash") == sha256_json(data.get("observations")),
        }

    def list_datasets(self) -> List[Dict[str, Any]]:
        out = []
        for p in sorted(self.datasets_dir.glob("*.json"), reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({
                    "dataset_id": d.get("dataset_id", p.stem),
                    "saved_at_utc": d.get("saved_at_utc"),
                    "n_records": d.get("n_records"),
                    "manifest": d.get("manifest", {}),
                    "integrity_ok": self.verify_dataset(d).get("ok"),
                })
            except Exception:
                out.append({"dataset_id": p.stem, "error": "unreadable"})
        return out

    def export_dataset(self, dataset_id: str, export_dir: Path) -> Path:
        data = self.load_dataset(dataset_id, verify=True)
        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        out = export_dir / f"{dataset_id}.json"
        out.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
        # also write a small manifest file
        (export_dir / f"{dataset_id}.manifest.json").write_text(
            json.dumps({"dataset_id": dataset_id, "integrity": data.get("integrity"), "manifest": data.get("manifest")}, indent=2, default=_json_default),
            encoding="utf-8",
        )
        return out

    def import_dataset(self, path: Path) -> Dict[str, Any]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        verification = self.verify_dataset(data)
        if not verification.get("ok"):
            raise ValueError(f"Dataset integrity check failed: {verification}")
        dataset_id = data.get("dataset_id") or f"import_{sha256_json(data)[:12]}"
        # do not overwrite silently if different content exists
        target = self.datasets_dir / f"{dataset_id}.json"
        if target.exists():
            existing = json.loads(target.read_text(encoding="utf-8"))
            if sha256_json(existing) != sha256_json(data):
                dataset_id = f"{dataset_id}_import_{sha256_json(data)[:8]}"
                data["dataset_id"] = dataset_id
                target = self.datasets_dir / f"{dataset_id}.json"
        target.write_text(json.dumps(data, indent=2, default=_json_default), encoding="utf-8")
        return {"dataset_id": dataset_id, "path": str(target), "verification": verification}
