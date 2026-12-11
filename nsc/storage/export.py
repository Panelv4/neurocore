from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from nsc.experiments.manager import ExperimentManager
from nsc.experiments.models import SessionManifest


def _safe_name(name: str) -> str:
    out = "".join(c for c in name if c.isalnum() or c in ("-", "_"))
    return out or "session"


def export_session_csv_bundle(manager: ExperimentManager, experiment_id: str) -> Path:
    """Export a session as a self-contained CSV/JSON bundle folder.

    Contains manifest.json, raw.csv (if present), events.json, and copies of
    processed/features CSVs. This preserves NSC metadata without claiming BIDS.
    """
    manifest = manager.load_manifest(experiment_id)
    session_dir = manager._session_dir(experiment_id)
    out_dir = session_dir / "exports" / f"csv_bundle_{_safe_name(experiment_id)}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # manifest
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # raw
    raw = session_dir / "raw.csv"
    if raw.exists():
        shutil.copy2(raw, out_dir / "raw.csv")
    # events
    events = session_dir / "events.json"
    if events.exists():
        shutil.copy2(events, out_dir / "events.json")
    # derived
    for kind in ("processed", "features"):
        src = session_dir / kind
        if src.exists():
            dst = out_dir / kind
            dst.mkdir(exist_ok=True)
            for p in src.glob("*.csv"):
                shutil.copy2(p, dst / p.name)
            for p in src.glob("*.json"):
                shutil.copy2(p, dst / p.name)

    readme = f"""NSC CSV Export Bundle
====================

experiment_id: {manifest.experiment_id}
created_at_utc: {manifest.created_at_utc}
source_type: {manifest.source_type}
data_origin: {manifest.data_origin}
sampling_rate_hz: {manifest.sampling_rate_hz}

This bundle is an NSC-native export (CSV + JSON). It preserves raw samples,
metadata, events, and derived outputs. Raw data is not overwritten by processing.

Note: This is not an EDF/BIDS binary dataset. See the BIDS-inspired bundle export
for BIDS-style metadata files.
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    return out_dir


def export_bids_inspired_bundle(manager: ExperimentManager, experiment_id: str) -> Path:
    """Export a BIDS-inspired metadata bundle.

    IMPORTANT: NSC 0.1 does NOT write EDF/BrainVision binaries. BIDS EEG requires
    EDF or BrainVision for raw EEG data. Therefore this export is labeled
    "BIDS-inspired" (metadata structure + channels/events/sidecar) and includes
    the raw CSV as a clearly-non-BIDS data payload. It is useful for metadata
    review and as a staging step toward full BIDS packaging.
    """
    manifest = manager.load_manifest(experiment_id)
    session_dir = manager._session_dir(experiment_id)
    label = _safe_name(manifest.participant_pseudonym or "participant001")
    task = _safe_name(manifest.task_description.replace(" ", "_")[:30] or "task")
    out_dir = session_dir / "exports" / f"bids_inspired_{_safe_name(experiment_id)}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # dataset_description.json
    dataset_description = {
        "Name": "NSC Export (BIDS-inspired, not fully BIDS-compliant)",
        "BIDSVersion": "1.10.0 (reference; not validated)",
        "DatasetType": "raw",
        "GeneratedBy": [
            {
                "Name": "Neural Signal Catcher",
                "Version": manifest.software_version,
                "Description": "Synthetic EEG research prototype export. Raw data payload is CSV (non-BIDS).",
            }
        ],
        "SourceDatasets": [],
        "Notes": (
            "NSC 0.1 exports BIDS-inspired metadata files but does not produce EDF/BrainVision raw binaries. "
            "Do not claim this bundle passes BIDS validation without conversion."
        ),
    }
    (out_dir / "dataset_description.json").write_text(
        json.dumps(dataset_description, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # participants.tsv
    participants_path = out_dir / "participants.tsv"
    with participants_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["participant_id", "species", "notes"], delimiter="\t")
        w.writeheader()
        w.writerow({
            "participant_id": f"sub-{label}",
            "species": "n/a",
            "notes": "Pseudonymized label only; no personal identity stored.",
        })

    sub_dir = out_dir / f"sub-{label}" / "eeg"
    sub_dir.mkdir(parents=True, exist_ok=True)
    base = f"sub-{label}_task-{task}"
    base_eeg = f"{base}_eeg"

    # sidecar eeg.json (BIDS-style keys)
    eeg_json = {
        "TaskName": task,
        "TaskDescription": manifest.task_description,
        "InstitutionName": "n/a",
        "Manufacturer": "NSC / BrainFlow (synthetic)" if "brainflow" in (manifest.source_type or "") else "NSC (synthetic/imported)",
        "ManufacturersModelName": manifest.source_name,
        "SamplingFrequency": manifest.sampling_rate_hz,
        "EEGReference": "n/a (synthetic/software source; no physical reference electrode)",
        "PowerLineFrequency": "n/a",
        "SoftwareFilters": "n/a",
        "RecordingType": "continuous",
        "RecordingDuration": None,
        "SubjectArtefactDescription": "Synthetic software-generated signal; not a human recording.",
        "NSC_DataOrigin": manifest.data_origin,
        "NSC_SourceType": manifest.source_type,
        "NSC_BoardId": manifest.board_id,
        "NSC_SoftwareVersion": manifest.software_version,
        "NSC_SchemaVersion": manifest.schema_version,
        "NSC_Note": "Raw payload is CSV (non-BIDS). Convert to EDF/BrainVision for BIDS raw compliance.",
    }
    (sub_dir / f"{base_eeg}.json").write_text(json.dumps(eeg_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # channels.tsv
    channels_path = sub_dir / f"{base}_channels.tsv"
    with channels_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["name", "type", "units", "description", "sampling_frequency", "reference"]
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for ch in (manifest.channel_config or []):
            # BIDS expects type like EEG/EOG/ECG/EMG/MISC/TRIG etc.
            ch_type = str(ch.get("type", "MISC")).upper()
            if ch_type == "ACCEL":
                ch_type = "MISC"
            if ch_type == "GYRO":
                ch_type = "MISC"
            if ch_type == "TIMESTAMP":
                ch_type = "MISC"
            if ch_type == "MARKER":
                ch_type = "TRIG"
            if ch_type not in {"EEG", "EOG", "ECG", "EMG", "MISC", "TRIG", "REF", "GSR", "PPG", "RESP", "TEMP"}:
                ch_type = "MISC"
            w.writerow({
                "name": ch.get("name", f"row_{ch.get('row_index', '')}"),
                "type": ch_type,
                "units": ch.get("units", "n/a"),
                "description": f"NSC row_index={ch.get('row_index')}",
                "sampling_frequency": manifest.sampling_rate_hz,
                "reference": "n/a",
            })

    # events.tsv
    events_src = session_dir / "events.json"
    events: List[Dict[str, Any]] = []
    if events_src.exists():
        try:
            events = json.loads(events_src.read_text(encoding="utf-8"))
        except Exception:
            events = []
    events_path = sub_dir / f"{base}_events.tsv"
    with events_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["onset", "duration", "trial_type", "value", "sample_index", "notes"]
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        w.writeheader()
        for ev in events:
            w.writerow({
                "onset": ev.get("timestamp_s", ""),
                "duration": 0,
                "trial_type": ev.get("label", "event"),
                "value": ev.get("value", ""),
                "sample_index": ev.get("sample_index", ""),
                "notes": ev.get("notes", ""),
            })

    # raw payload (CSV, non-BIDS) + manifest copy
    raw = session_dir / "raw.csv"
    if raw.exists():
        shutil.copy2(raw, sub_dir / f"{base_eeg}_data.csv")
    (sub_dir / f"{base_eeg}_manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    readme = f"""BIDS-inspired NSC export
========================

This folder contains BIDS-style metadata files for an NSC session:
- dataset_description.json
- participants.tsv
- sub-*/eeg/*_eeg.json
- sub-*/eeg/*_channels.tsv
- sub-*/eeg/*_events.tsv

IMPORTANT LIMITATION (honest):
BIDS EEG raw data is expected in EDF or BrainVision Core Data Format. NSC 0.1
does NOT generate EDF/BrainVision binaries. The raw payload here is CSV
(`*_data.csv`) for inspection and internal interoperability.

Data origin: {manifest.data_origin}
Source type: {manifest.source_type}
This export must not be represented as a fully BIDS-validated dataset.
"""
    (out_dir / "README.txt").write_text(readme, encoding="utf-8")
    return out_dir
