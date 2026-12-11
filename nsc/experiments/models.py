from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def new_id(prefix: str = "exp") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@dataclass
class EventMarker:
    timestamp_s: float
    label: str
    value: float = 0.0
    sample_index: Optional[int] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SessionManifest:
    schema_version: str = "nsc.session.v0.1"
    experiment_id: str = ""
    created_at_utc: str = ""
    ended_at_utc: Optional[str] = None
    operator_label: str = "project_owner"
    participant_pseudonym: str = "participant_001"
    task_description: str = ""
    notes: str = ""
    source_type: str = "unknown"  # synthetic_brainflow / synthetic_nsc / imported_file
    source_name: str = ""
    board_id: Optional[int] = None
    sampling_rate_hz: int = 0
    channel_config: List[Dict[str, Any]] = field(default_factory=list)
    timestamp_channel: Optional[int] = None
    marker_channel: Optional[int] = None
    data_origin: str = "unknown"  # synthetic_brainflow / synthetic_nsc / imported_file / real_device
    software_version: str = "0.1.0"
    brainflow_version: Optional[str] = None
    status: str = "created"  # created / recording / stopped / imported / error
    data_quality: Dict[str, Any] = field(default_factory=dict)
    processing_history: List[Dict[str, Any]] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SessionManifest":
        # tolerate unknown/missing fields
        known = {f.name for f in SessionManifest.__dataclass_fields__.values()}  # type: ignore
        filtered = {k: v for k, v in d.items() if k in known}
        return SessionManifest(**filtered)
