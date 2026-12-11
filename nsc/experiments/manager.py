from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .models import SessionManifest, EventMarker, new_id, utc_now_iso


class ExperimentManager:
    """Local-first experiment/session store.

    Layout:
      <root>/experiments/<experiment_id>/manifest.json
      <root>/experiments/<experiment_id>/raw.csv
      <root>/experiments/<experiment_id>/events.json
      <root>/experiments/<experiment_id>/processed/*.csv
      <root>/experiments/<experiment_id>/features/*.csv
      <root>/experiments/<experiment_id>/exports/...
    """

    def __init__(self, root: Optional[str | Path] = None):
        self.root = Path(root) if root else Path.cwd() / "nsc_data"
        self.experiments_dir = self.root / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, experiment_id: str) -> Path:
        safe = "".join(c for c in experiment_id if c.isalnum() or c in ("-", "_"))
        if not safe:
            raise ValueError("Invalid experiment_id")
        return self.experiments_dir / safe

    def create_session(self, manifest: SessionManifest) -> SessionManifest:
        if not manifest.experiment_id:
            manifest.experiment_id = new_id("exp")
        if not manifest.created_at_utc:
            manifest.created_at_utc = utc_now_iso()
        session_dir = self._session_dir(manifest.experiment_id)
        session_dir.mkdir(parents=True, exist_ok=False)
        (session_dir / "processed").mkdir(exist_ok=True)
        (session_dir / "features").mkdir(exist_ok=True)
        (session_dir / "exports").mkdir(exist_ok=True)
        manifest.files.setdefault("manifest", "manifest.json")
        manifest.files.setdefault("events", "events.json")
        self.save_manifest(manifest)
        self.save_events(manifest.experiment_id, [])
        return manifest

    def save_manifest(self, manifest: SessionManifest) -> Path:
        session_dir = self._session_dir(manifest.experiment_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        path = session_dir / "manifest.json"
        path.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_manifest(self, experiment_id: str) -> SessionManifest:
        path = self._session_dir(experiment_id) / "manifest.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        return SessionManifest.from_dict(data)

    def list_sessions(self) -> List[Dict[str, Any]]:
        sessions = []
        if not self.experiments_dir.exists():
            return sessions
        for child in sorted(self.experiments_dir.iterdir()):
            if not child.is_dir():
                continue
            manifest_path = child / "manifest.json"
            if not manifest_path.exists():
                continue
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                sessions.append({
                    "experiment_id": m.get("experiment_id", child.name),
                    "created_at_utc": m.get("created_at_utc"),
                    "ended_at_utc": m.get("ended_at_utc"),
                    "status": m.get("status"),
                    "source_type": m.get("source_type"),
                    "data_origin": m.get("data_origin"),
                    "sampling_rate_hz": m.get("sampling_rate_hz"),
                    "task_description": m.get("task_description"),
                    "participant_pseudonym": m.get("participant_pseudonym"),
                })
            except Exception:
                sessions.append({"experiment_id": child.name, "error": "Failed to read manifest"})
        # newest first
        sessions.sort(key=lambda x: x.get("created_at_utc") or "", reverse=True)
        return sessions

    def save_raw_csv(
        self,
        experiment_id: str,
        data: np.ndarray,
        row_headers: Optional[List[str]] = None,
        timestamp_channel: Optional[int] = None,
        marker_channel: Optional[int] = None,
    ) -> Path:
        """Save raw 2D array (n_rows x n_samples) to raw.csv.

        `row_headers` should have one name per row index. If omitted, generic
        names are generated. Timestamp/marker channels are named explicitly when
        indices are provided.
        """
        session_dir = self._session_dir(experiment_id)
        session_dir.mkdir(parents=True, exist_ok=True)
        path = session_dir / "raw.csv"
        x = np.asarray(data, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("data must be 2D (n_rows x n_samples)")
        n_rows, n_samples = x.shape

        if row_headers is None:
            row_headers = [f"row_{r}" for r in range(n_rows)]
        if len(row_headers) != n_rows:
            # best-effort: pad/truncate
            base = [f"row_{r}" for r in range(n_rows)]
            for i, name in enumerate(row_headers[:n_rows]):
                base[i] = str(name)
            row_headers = base
        else:
            row_headers = [str(h) for h in row_headers]

        # Enforce canonical names for timestamp/marker rows.
        if timestamp_channel is not None and 0 <= timestamp_channel < n_rows:
            row_headers[timestamp_channel] = "timestamp_s"
        if marker_channel is not None and 0 <= marker_channel < n_rows:
            row_headers[marker_channel] = "marker"

        # Write transposed as rows=samples, cols=rows for CSV friendliness.
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row_headers)
            chunk = 5000
            for start in range(0, n_samples, chunk):
                end = min(n_samples, start + chunk)
                block = x[:, start:end].T
                writer.writerows(block.tolist())

        # Update manifest
        try:
            manifest = self.load_manifest(experiment_id)
            manifest.files["raw"] = "raw.csv"
            manifest.data_quality["raw_shape_rows"] = int(n_rows)
            manifest.data_quality["raw_shape_samples"] = int(n_samples)
            manifest.data_quality["raw_header_count"] = len(row_headers)
            self.save_manifest(manifest)
        except Exception:
            pass
        return path

    def load_raw_csv(self, experiment_id: str) -> Tuple[np.ndarray, List[str]]:
        path = self._session_dir(experiment_id) / "raw.csv"
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)
            rows = []
            for row in reader:
                rows.append([float(v) for v in row])
        if not rows:
            return np.zeros((len(headers), 0), dtype=np.float64), headers
        arr = np.asarray(rows, dtype=np.float64).T  # back to (n_rows, n_samples)
        return arr, headers

    def save_events(self, experiment_id: str, events: List[EventMarker]) -> Path:
        path = self._session_dir(experiment_id) / "events.json"
        payload = [e.to_dict() for e in events]
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_events(self, experiment_id: str) -> List[EventMarker]:
        path = self._session_dir(experiment_id) / "events.json"
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        out = []
        for item in data:
            out.append(EventMarker(**item))
        return out

    def append_event(self, experiment_id: str, event: EventMarker) -> None:
        events = self.load_events(experiment_id)
        events.append(event)
        self.save_events(experiment_id, events)

    def save_derived_csv(self, experiment_id: str, kind: str, name: str, rows: List[Dict[str, Any]]) -> Path:
        if kind not in ("processed", "features", "exports"):
            raise ValueError("kind must be processed, features, or exports")
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
        if not safe:
            safe = "output.csv"
        if not safe.endswith(".csv"):
            safe += ".csv"
        session_dir = self._session_dir(experiment_id)
        path = session_dir / kind / safe
        path.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            path.write_text("", encoding="utf-8")
            return path
        # union of keys
        headers: List[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    headers.append(k)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return path

    def save_json(self, experiment_id: str, kind: str, name: str, payload: Any) -> Path:
        if kind not in ("processed", "features", "exports", ""):
            raise ValueError("invalid kind")
        safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", "."))
        if not safe.endswith(".json"):
            safe += ".json"
        session_dir = self._session_dir(experiment_id)
        path = (session_dir / kind / safe) if kind else (session_dir / safe)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def integrity_check(self, experiment_id: str) -> Dict[str, Any]:
        session_dir = self._session_dir(experiment_id)
        report: Dict[str, Any] = {"experiment_id": experiment_id, "ok": True, "checks": []}
        def add(name: str, ok: bool, detail: str = ""):
            report["checks"].append({"name": name, "ok": ok, "detail": detail})
            if not ok:
                report["ok"] = False

        manifest_path = session_dir / "manifest.json"
        add("manifest_exists", manifest_path.exists(), str(manifest_path))
        if not manifest_path.exists():
            return report
        manifest = self.load_manifest(experiment_id)
        raw_path = session_dir / "raw.csv"
        add("raw_exists", raw_path.exists(), str(raw_path))
        events_path = session_dir / "events.json"
        add("events_exists", events_path.exists(), str(events_path))

        if raw_path.exists():
            try:
                data, headers = self.load_raw_csv(experiment_id)
                add("raw_loadable", True, f"shape={data.shape}")
                # channel/row count sanity
                expected_rows = manifest.data_quality.get("raw_shape_rows")
                if expected_rows is not None:
                    add("raw_row_count_matches", int(expected_rows) == data.shape[0],
                        f"expected={expected_rows} actual={data.shape[0]}")
                if manifest.sampling_rate_hz and manifest.timestamp_channel is not None:
                    # timestamp monotonicity check best-effort
                    ts_name = "timestamp_s"
                    if ts_name in headers:
                        ts_row = headers.index(ts_name)
                        ts = data[ts_row]
                        if ts.size > 1:
                            mono = bool(np.all(np.diff(ts) >= -1e-6))
                            add("timestamps_monotonic_non_decreasing", mono,
                                f"min_step={float(np.min(np.diff(ts))):.6f}s")
            except Exception as e:
                add("raw_loadable", False, str(e))

        return report

    def import_csv_as_session(
        self,
        csv_path: str | Path,
        sampling_rate_hz: int,
        source_name: str = "Imported CSV",
        participant_pseudonym: str = "participant_001",
        task_description: str = "Imported dataset",
        notes: str = "",
    ) -> SessionManifest:
        """Import a CSV file as a new NSC session.

        Expected format: header row with column names, numeric rows. Rows are
        treated as samples and columns as channels/rows. This is compatible with
        NSC raw.csv exports.
        """
        csv_path = Path(csv_path)
        data, headers = self.load_csv_file(csv_path)
        manifest = SessionManifest(
            experiment_id=new_id("exp"),
            created_at_utc=utc_now_iso(),
            operator_label="project_owner",
            participant_pseudonym=participant_pseudonym,
            task_description=task_description,
            notes=notes,
            source_type="imported_file",
            source_name=source_name,
            sampling_rate_hz=int(sampling_rate_hz),
            data_origin="imported_file",
            status="imported",
            channel_config=[
                {"row_index": i, "name": h, "type": "unknown", "units": "unknown"}
                for i, h in enumerate(headers)
            ],
        )
        # Try to detect timestamp/marker columns
        for i, h in enumerate(headers):
            hl = h.lower().strip()
            if hl in ("timestamp_s", "timestamp", "time_s", "timestamps"):
                manifest.timestamp_channel = i
                manifest.channel_config[i]["type"] = "timestamp"
                manifest.channel_config[i]["units"] = "s"
            if hl in ("marker", "markers", "event"):
                manifest.marker_channel = i
                manifest.channel_config[i]["type"] = "marker"

        self.create_session(manifest)
        self.save_raw_csv(
            manifest.experiment_id,
            data,
            row_headers=headers,
            timestamp_channel=manifest.timestamp_channel,
            marker_channel=manifest.marker_channel,
        )
        manifest.files["raw"] = "raw.csv"
        manifest.data_quality["raw_shape_rows"] = int(data.shape[0])
        manifest.data_quality["raw_shape_samples"] = int(data.shape[1])
        manifest.data_quality["import_source_path"] = str(csv_path)
        self.save_manifest(manifest)
        return manifest

    @staticmethod
    def load_csv_file(csv_path: str | Path) -> Tuple[np.ndarray, List[str]]:
        """Load a CSV where rows=samples and cols=channels. Returns (n_rows x n_samples), headers."""
        csv_path = Path(csv_path)
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            headers = next(reader)
            rows: List[List[float]] = []
            for row in reader:
                if not row:
                    continue
                rows.append([float(v) for v in row])
        if not rows:
            return np.zeros((len(headers), 0), dtype=np.float64), [str(h) for h in headers]
        arr = np.asarray(rows, dtype=np.float64).T
        return arr, [str(h) for h in headers]
