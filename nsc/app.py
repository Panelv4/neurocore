from __future__ import annotations

import argparse
import json
import os
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from nsc import __version__
from nsc.acquisition import (
    AcquisitionState,
    BrainFlowSyntheticSource,
    SimulatedSignalSource,
    SignalSource,
)
from nsc.experiments import EventMarker, ExperimentManager, SessionManifest, utc_now_iso
from nsc.features import extract_features
from nsc.ml import run_demo_pipeline
from nsc.processing import (
    assess_signal_quality,
    bandpass_filter,
    baseline_correct,
    compute_bandpowers,
    compute_psd_welch,
    detrend_signal,
    get_brainflow_bandpower_info,
    notch_filter,
)
from nsc.storage import export_bids_inspired_bundle, export_session_csv_bundle


def _json_default(obj: Any):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except Exception:
        return default


class NSCState:
    def __init__(self, data_root: Path):
        self.lock = threading.Lock()
        self.data_root = data_root
        self.manager = ExperimentManager(data_root)
        self.source: Optional[SignalSource] = None
        self.source_kind: str = "brainflow_synthetic"
        self.current_experiment_id: Optional[str] = None
        self.last_saved_experiment_id: Optional[str] = None
        self.last_quality: Optional[Dict[str, Any]] = None
        self.last_processing: Optional[Dict[str, Any]] = None
        self.last_features: Optional[Dict[str, Any]] = None
        self.last_ml_report: Optional[Dict[str, Any]] = None
        self._pending_manifest: Optional[SessionManifest] = None
        self._pending_events: List[Dict[str, Any]] = []

    def get_or_create_source(self, kind: str, config: Optional[Dict[str, Any]] = None) -> SignalSource:
        config = config or {}
        with self.lock:
            if self.source is not None:
                # if same kind and idle/stopped/error, reuse; otherwise require stop
                if self.source_kind == kind:
                    return self.source
                # different kind: only switch when not running
                if self.source.state in (AcquisitionState.RUNNING, AcquisitionState.PAUSED, AcquisitionState.STARTING):
                    raise RuntimeError("Stop the current source before switching source type")
                self.source = None

            if kind == "brainflow_synthetic":
                if BrainFlowSyntheticSource is None:
                    raise RuntimeError("BrainFlow source is not available in this environment")
                source = BrainFlowSyntheticSource()
            elif kind == "synthetic_nsc":
                sr = _safe_int(config.get("sampling_rate_hz", 250), 250)
                n_ch = _safe_int(config.get("n_channels", 8), 8)
                n_ch = max(1, min(n_ch, 16))
                source = SimulatedSignalSource(sampling_rate_hz=sr, n_channels=n_ch)
            else:
                raise ValueError(f"Unknown source kind: {kind}")

            self.source = source
            self.source_kind = kind
            return source

    def source_status(self) -> Dict[str, Any]:
        with self.lock:
            source = self.source
            kind = self.source_kind
            current_experiment_id = self.current_experiment_id
            last_saved = self.last_saved_experiment_id
        if source is None:
            # Return descriptor-like info without instantiating BrainFlow if unavailable.
            return {
                "source_kind": kind,
                "state": "idle",
                "message": "No source started yet.",
                "current_experiment_id": current_experiment_id,
                "last_saved_experiment_id": last_saved,
            }
        st = source.status()
        st["source_kind"] = kind
        st["current_experiment_id"] = current_experiment_id
        st["last_saved_experiment_id"] = last_saved
        return st


STATE: Optional[NSCState] = None


def get_state() -> NSCState:
    global STATE
    if STATE is None:
        root = Path(os.environ.get("NSC_DATA_ROOT", Path.cwd() / "nsc_data"))
        STATE = NSCState(root)
    return STATE


def _row_headers_for_source(source: SignalSource) -> List[str]:
    d = source.descriptor()
    headers = [f"row_{i}" for i in range(d.num_rows)]
    # map known channel rows
    for ch in d.channels:
        if 0 <= ch.row_index < len(headers):
            headers[ch.row_index] = ch.name
    if d.timestamp_channel is not None and 0 <= d.timestamp_channel < len(headers):
        headers[d.timestamp_channel] = "timestamp_s"
    if d.marker_channel is not None and 0 <= d.marker_channel < len(headers):
        headers[d.marker_channel] = "marker"
    if d.package_num_channel is not None and 0 <= d.package_num_channel < len(headers):
        headers[d.package_num_channel] = "package_num"
    return headers


def _manifest_for_source(source: SignalSource, operator_label: str, participant: str, task: str, notes: str) -> SessionManifest:
    d = source.descriptor()
    # Try to record brainflow version
    bf_version = None
    try:
        import brainflow
        bf_version = getattr(brainflow, "__version__", None)
    except Exception:
        bf_version = None
    manifest = SessionManifest(
        experiment_id="",
        created_at_utc=utc_now_iso(),
        operator_label=operator_label or "project_owner",
        participant_pseudonym=participant or "participant_001",
        task_description=task or "Synthetic acquisition session",
        notes=notes or "",
        source_type=d.source_type,
        source_name=d.name,
        board_id=d.board_id,
        sampling_rate_hz=int(d.sampling_rate_hz),
        channel_config=[
            {"row_index": c.row_index, "name": c.name, "type": c.type, "units": c.units}
            for c in d.channels
        ],
        timestamp_channel=d.timestamp_channel,
        marker_channel=d.marker_channel,
        data_origin=d.source_type,
        software_version=__version__,
        brainflow_version=bf_version,
        status="created",
    )
    return manifest


def _selected_channel_rows(source: SignalSource, requested: Optional[List[str]]) -> List[Dict[str, Any]]:
    d = source.descriptor()
    available = [c for c in d.channels if c.type == "eeg"]
    if not available:
        available = list(d.channels)
    if not requested:
        return [{"row_index": c.row_index, "name": c.name, "type": c.type, "units": c.units} for c in available[:8]]

    wanted = {str(x) for x in requested}
    selected = [
        {"row_index": c.row_index, "name": c.name, "type": c.type, "units": c.units}
        for c in d.channels
        if c.name in wanted or str(c.row_index) in wanted
    ]
    if not selected:
        selected = [{"row_index": c.row_index, "name": c.name, "type": c.type, "units": c.units} for c in available[:8]]
    return selected


def _downsample_for_display(x: np.ndarray, max_points: int) -> np.ndarray:
    # x: (n_channels, n_samples)
    if x.ndim != 2:
        return x
    n = x.shape[1]
    if n <= max_points:
        return x
    # simple stride downsample (preserves shape, cheap)
    step = int(np.ceil(n / max_points))
    return x[:, ::step]


class NSCHandler(BaseHTTPRequestHandler):
    server_version = "NSC/0.1"

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if not raw:
            return {}
        try:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, dict):
                return obj
            return {"value": obj}
        except Exception:
            return {}

    def log_message(self, fmt: str, *args: Any) -> None:
        # quieter console; keep errors visible
        if " 200 " in (fmt % args) or " 304 " in (fmt % args):
            return
        super().log_message(fmt, *args)

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get()
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(e)})

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(e)})

    def _handle_get(self) -> None:
        state = get_state()
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(200, {"ok": True, "version": __version__})
            return

        if path == "/api/status":
            st = state.source_status()
            with state.lock:
                st["data_root"] = str(state.data_root)
                st["last_saved_experiment_id"] = state.last_saved_experiment_id
                st["last_ml_report_summary"] = (
                    {
                        "status": state.last_ml_report.get("status"),
                        "test_accuracy": state.last_ml_report.get("metrics", {}).get("test", {}).get("accuracy"),
                    }
                    if state.last_ml_report else None
                )
            self._send_json(200, {"ok": True, "status": st})
            return

        if path == "/api/source/descriptor":
            source_kind = (qs.get("kind", [state.source_kind])[0] or state.source_kind).strip()
            try:
                source = state.get_or_create_source(source_kind)
                d = source.descriptor()
                # Also include BrainFlow bandpower info if brainflow is active
                bp_info = None
                if source_kind == "brainflow_synthetic":
                    try:
                        bp_info = get_brainflow_bandpower_info(d.sampling_rate_hz, True)
                    except Exception:
                        bp_info = None
                self._send_json(200, {
                    "ok": True,
                    "descriptor": {
                        "source_type": d.source_type,
                        "name": d.name,
                        "board_id": d.board_id,
                        "sampling_rate_hz": d.sampling_rate_hz,
                        "num_rows": d.num_rows,
                        "timestamp_channel": d.timestamp_channel,
                        "marker_channel": d.marker_channel,
                        "notes": d.notes,
                        "channels": [
                            {"row_index": c.row_index, "name": c.name, "type": c.type, "units": c.units}
                            for c in d.channels
                        ],
                    },
                    "bandpower_info": bp_info,
                })
            except Exception as e:
                self._send_json(400, {"ok": False, "error": str(e)})
            return

        if path == "/api/acquisition/latest":
            n = _safe_int(qs.get("n", ["500"])[0], 500)
            n = max(10, min(n, 5000))
            channels_param = qs.get("channels", [""])[0]
            requested = [c for c in channels_param.split(",") if c.strip()] if channels_param else None
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(200, {"ok": True, "state": "idle", "channels": [], "timestamps": [], "data": []})
                return
            d = source.descriptor()
            data = source.get_latest(n)
            selected = _selected_channel_rows(source, requested)
            if data.size == 0:
                self._send_json(200, {
                    "ok": True,
                    "state": source.state.value,
                    "sampling_rate_hz": d.sampling_rate_hz,
                    "channels": selected,
                    "timestamps": [],
                    "series": {ch["name"]: [] for ch in selected},
                })
                return

            # timestamps
            timestamps: List[float] = []
            if d.timestamp_channel is not None and d.timestamp_channel < data.shape[0]:
                timestamps = data[d.timestamp_channel, :].astype(float).tolist()
            else:
                timestamps = list(range(data.shape[1]))

            # downsample for display
            # Build selected matrix
            row_indices = [int(ch["row_index"]) for ch in selected]
            sel = data[row_indices, :]
            sel = _downsample_for_display(sel, max_points=1200)
            ts_arr = np.asarray(timestamps, dtype=np.float64)
            if ts_arr.size > sel.shape[1]:
                step = int(np.ceil(ts_arr.size / sel.shape[1]))
                ts_arr = ts_arr[::step]
            ts_arr = ts_arr[:sel.shape[1]]

            series = {selected[i]["name"]: sel[i].astype(float).tolist() for i in range(len(selected))}
            self._send_json(200, {
                "ok": True,
                "state": source.state.value,
                "source_type": d.source_type,
                "source_name": d.name,
                "sampling_rate_hz": d.sampling_rate_hz,
                "n_samples": int(data.shape[1]),
                "display_n_samples": int(sel.shape[1]),
                "channels": selected,
                "timestamps": ts_arr.astype(float).tolist(),
                "series": series,
            })
            return

        if path == "/api/experiments":
            sessions = state.manager.list_sessions()
            self._send_json(200, {"ok": True, "experiments": sessions})
            return

        if path == "/api/experiments/load":
            exp_id = (qs.get("id", [""])[0] or "").strip()
            if not exp_id:
                self._send_json(400, {"ok": False, "error": "Missing id"})
                return
            manifest = state.manager.load_manifest(exp_id)
            integrity = state.manager.integrity_check(exp_id)
            self._send_json(200, {"ok": True, "manifest": manifest.to_dict(), "integrity": integrity})
            return

        # Static UI
        self._serve_static(path)
        return

    def _handle_post(self) -> None:
        state = get_state()
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json_body()

        if path == "/api/source/select":
            kind = str(body.get("kind", "brainflow_synthetic"))
            config = body.get("config") or {}
            source = state.get_or_create_source(kind, config)
            self._send_json(200, {"ok": True, "status": source.status()})
            return

        if path == "/api/acquisition/start":
            kind = str(body.get("kind", state.source_kind))
            config = body.get("config") or {}
            participant = str(body.get("participant_pseudonym", "participant_001"))
            task = str(body.get("task_description", "Synthetic acquisition session"))
            notes = str(body.get("notes", ""))
            operator = str(body.get("operator_label", "project_owner"))
            source = state.get_or_create_source(kind, config)
            if source.state not in (AcquisitionState.RUNNING, AcquisitionState.STARTING, AcquisitionState.PAUSED):
                source.start()
            with state.lock:
                # New experiment metadata for this run (saved on stop/save).
                state.current_experiment_id = None
                state._pending_manifest = _manifest_for_source(source, operator, participant, task, notes)
                state._pending_events = []
            self._send_json(200, {"ok": True, "status": source.status()})
            return

        if path == "/api/acquisition/stop":
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            source.stop()
            self._send_json(200, {"ok": True, "status": source.status()})
            return

        if path == "/api/acquisition/pause":
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            source.pause()
            self._send_json(200, {"ok": True, "status": source.status()})
            return

        if path == "/api/acquisition/resume":
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            source.resume()
            self._send_json(200, {"ok": True, "status": source.status()})
            return

        if path == "/api/acquisition/marker":
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            value = _safe_float(body.get("value", 1.0), 1.0)
            label = str(body.get("label", "marker"))
            ts = 0.0
            d = source.descriptor()
            latest = source.get_latest(1)
            if latest.size > 0 and d.timestamp_channel is not None and d.timestamp_channel < latest.shape[0]:
                ts = float(latest[d.timestamp_channel, -1])
            source.insert_marker(value)
            # store event in current/pending session after save; we keep it in memory for now
            event = {"timestamp_s": ts, "label": label, "value": value, "sample_index": None, "notes": str(body.get("notes", ""))}
            with state.lock:
                events = getattr(state, "_pending_events", None)
                if events is None:
                    events = []
                    setattr(state, "_pending_events", events)
                events.append(event)
            self._send_json(200, {"ok": True, "event": event})
            return

        if path == "/api/recording/save":
            with state.lock:
                source = state.source
                pending = getattr(state, "_pending_manifest", None)
                pending_events = list(getattr(state, "_pending_events", []) or [])
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            data = source.get_all_recorded()
            if data.size == 0:
                self._send_json(400, {"ok": False, "error": "No recorded samples to save"})
                return
            d = source.descriptor()
            manifest = pending or _manifest_for_source(source, "project_owner", "participant_001", "Synthetic acquisition session", "")
            manifest.status = "stopped" if source.state in (AcquisitionState.STOPPED, AcquisitionState.PAUSED) else source.state.value
            manifest.ended_at_utc = utc_now_iso()
            # Allow UI overrides
            for field in ("task_description", "notes", "participant_pseudonym", "operator_label"):
                if body.get(field):
                    setattr(manifest, field, str(body[field]))
            # If we already saved this run, create a new session to avoid overwriting raw.
            with state.lock:
                current_id = state.current_experiment_id
            if current_id:
                manifest = SessionManifest.from_dict(manifest.to_dict())
                manifest.experiment_id = ""
                manifest.created_at_utc = utc_now_iso()
            manifest = state.manager.create_session(manifest)
            row_headers = _row_headers_for_source(source)
            raw_path = state.manager.save_raw_csv(
                manifest.experiment_id,
                data,
                row_headers=row_headers,
                timestamp_channel=d.timestamp_channel,
                marker_channel=d.marker_channel,
            )
            # Save events
            events = [EventMarker(**e) for e in pending_events]
            state.manager.save_events(manifest.experiment_id, events)
            manifest.files["raw"] = "raw.csv"
            manifest.files["events"] = "events.json"
            manifest.data_quality["raw_shape_rows"] = int(data.shape[0])
            manifest.data_quality["raw_shape_samples"] = int(data.shape[1])
            # quick quality snapshot on EEG rows
            eeg_rows = [c.row_index for c in d.channels if c.type == "eeg"]
            if eeg_rows:
                eeg_data = data[eeg_rows, :]
                q = assess_signal_quality(eeg_data, [c.name for c in d.channels if c.type == "eeg"])
                manifest.data_quality["quality_snapshot"] = q.get("overall")
                state.manager.save_json(manifest.experiment_id, "processed", "quality_snapshot.json", q)
                with state.lock:
                    state.last_quality = q
            manifest.status = "saved"
            state.manager.save_manifest(manifest)
            with state.lock:
                state.current_experiment_id = manifest.experiment_id
                state.last_saved_experiment_id = manifest.experiment_id
            self._send_json(200, {
                "ok": True,
                "experiment_id": manifest.experiment_id,
                "raw_path": str(raw_path),
                "samples": int(data.shape[1]),
                "rows": int(data.shape[0]),
            })
            return

        if path == "/api/processing/run":
            # Run processing on the latest in-memory recording (or latest window)
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            d = source.descriptor()
            window_s = _safe_float(body.get("window_s", 4.0), 4.0)
            window_s = max(1.0, min(window_s, 30.0))
            n = int(window_s * d.sampling_rate_hz)
            data = source.get_latest(n)
            if data.size == 0:
                self._send_json(400, {"ok": False, "error": "No data available. Start acquisition first."})
                return

            eeg_channels = [c for c in d.channels if c.type == "eeg"]
            selected_names = body.get("channels")
            if isinstance(selected_names, list) and selected_names:
                wanted = {str(x) for x in selected_names}
                eeg_channels = [c for c in eeg_channels if c.name in wanted] or eeg_channels
            row_indices = [c.row_index for c in eeg_channels]
            names = [c.name for c in eeg_channels]
            sig = data[row_indices, :]
            sr = d.sampling_rate_hz

            steps = []
            out = np.array(sig, dtype=np.float64, copy=True)
            # Always preserve raw (sig) separately
            do_detrend = bool(body.get("detrend", True))
            do_notch = bool(body.get("notch", True))
            notch_type = str(body.get("notch_type", "fifty"))
            do_bandpass = bool(body.get("bandpass", True))
            low_hz = _safe_float(body.get("low_hz", 1.0), 1.0)
            high_hz = _safe_float(body.get("high_hz", 40.0), 40.0)
            do_baseline = bool(body.get("baseline", False))

            if do_detrend:
                out, stp = detrend_signal(out, "constant")
                steps.append(stp.to_dict())
            if do_notch:
                out, stp = notch_filter(out, sr, notch_type)
                steps.append(stp.to_dict())
            if do_bandpass:
                out, stp = bandpass_filter(out, sr, low_hz, high_hz, order=4, filter_type="butterworth_zero_phase")
                steps.append(stp.to_dict())
            if do_baseline:
                out, stp = baseline_correct(out, sr, 0.0, min(0.2, out.shape[1] / sr))
                steps.append(stp.to_dict())

            # PSD + bandpowers
            psd_summary = None
            bandpowers = None
            bp_info = None
            try:
                psd, psd_step = compute_psd_welch(out, sr)
                steps.append(psd_step.to_dict())
                # Return a small PSD summary for plotting (mean across selected channels)
                mean_psd = np.mean(psd.psd, axis=0) if psd.psd.ndim == 2 else psd.psd
                # limit points
                max_pts = 500
                idx = np.linspace(0, len(psd.freqs_hz) - 1, min(max_pts, len(psd.freqs_hz))).astype(int)
                psd_summary = {
                    "freqs_hz": psd.freqs_hz[idx].astype(float).tolist(),
                    "mean_psd": mean_psd[idx].astype(float).tolist(),
                    "nfft": psd.nfft,
                    "window": psd.window,
                }
            except Exception as e:
                psd_summary = {"error": str(e)}

            try:
                bp_info = get_brainflow_bandpower_info(sr, True)
            except Exception:
                bp_info = None

            try:
                bandpowers, bp_step = compute_bandpowers(out, sr, apply_filter=False)
                # We already filtered/detrended above; avoid double-filtering.
                steps.append(bp_step.to_dict())
                # attach BrainFlow constraint info for transparency
                bandpowers["brainflow_bandpower_reference_info"] = bp_info
            except Exception as e:
                bandpowers = {"error": str(e), "brainflow_bandpower_reference_info": bp_info}

            quality = assess_signal_quality(out, names)

            # Also produce a small processed preview for plotting
            preview = _downsample_for_display(out[:min(4, out.shape[0]), :], 800)
            raw_preview = _downsample_for_display(sig[:min(4, preview.shape[0]), :], preview.shape[1])

            result = {
                "ok": True,
                "sampling_rate_hz": sr,
                "window_s": window_s,
                "n_samples": int(sig.shape[1]),
                "channels": names,
                "steps": steps,
                "psd": psd_summary,
                "bandpowers": bandpowers,
                "quality": quality,
                "preview": {
                    "channels": names[:preview.shape[0]],
                    "raw": {names[i]: raw_preview[i].astype(float).tolist() for i in range(raw_preview.shape[0])},
                    "processed": {names[i]: preview[i].astype(float).tolist() for i in range(preview.shape[0])},
                },
                "notes": [
                    "Raw data is not modified. Processing is applied to an in-memory copy.",
                    "Bandpower reference info shows BrainFlow get_avg_band_powers minimum-window constraints at this sampling rate.",
                ],
            }
            with state.lock:
                state.last_processing = result
                state.last_quality = quality
            self._send_json(200, result)
            return

        if path == "/api/features/run":
            with state.lock:
                source = state.source
            if source is None:
                self._send_json(400, {"ok": False, "error": "No source"})
                return
            d = source.descriptor()
            window_s = _safe_float(body.get("window_s", 4.0), 4.0)
            window_s = max(1.0, min(window_s, 30.0))
            n = int(window_s * d.sampling_rate_hz)
            data = source.get_latest(n)
            if data.size == 0:
                self._send_json(400, {"ok": False, "error": "No data available"})
                return
            eeg_channels = [c for c in d.channels if c.type == "eeg"]
            row_indices = [c.row_index for c in eeg_channels]
            names = [c.name for c in eeg_channels]
            types = [c.type for c in eeg_channels]
            sig = data[row_indices, :]
            # Optional light preprocessing before features
            if bool(body.get("detrend", True)):
                sig, _ = detrend_signal(sig, "constant")
            if bool(body.get("bandpass", False)):
                sig, _ = bandpass_filter(sig, d.sampling_rate_hz, _safe_float(body.get("low_hz", 1.0), 1.0), _safe_float(body.get("high_hz", 40.0), 40.0))
            feats = extract_features(sig, d.sampling_rate_hz, names, types, include_spectral=True)
            with state.lock:
                state.last_features = feats
            self._send_json(200, {"ok": True, "result": feats})
            return

        if path == "/api/ml/run_demo":
            seed = _safe_int(body.get("seed", 42), 42)
            report = run_demo_pipeline(seed=seed)
            with state.lock:
                state.last_ml_report = report
            # Save report to last saved session if exists
            with state.lock:
                exp_id = state.last_saved_experiment_id
            if exp_id:
                try:
                    state.manager.save_json(exp_id, "features", "ml_demo_report.json", report)
                except Exception:
                    pass
            self._send_json(200, {"ok": True, "report": report})
            return

        if path == "/api/export/bundle":
            exp_id = str(body.get("experiment_id") or "").strip()
            if not exp_id:
                with state.lock:
                    exp_id = state.last_saved_experiment_id or ""
            if not exp_id:
                self._send_json(400, {"ok": False, "error": "No experiment_id and no saved session"})
                return
            kind = str(body.get("kind", "csv"))
            if kind == "bids":
                out = export_bids_inspired_bundle(state.manager, exp_id)
            else:
                out = export_session_csv_bundle(state.manager, exp_id)
            self._send_json(200, {"ok": True, "experiment_id": exp_id, "kind": kind, "path": str(out)})
            return

        if path == "/api/experiments/import_csv":
            csv_path = str(body.get("csv_path", "")).strip()
            sr = _safe_int(body.get("sampling_rate_hz", 250), 250)
            if not csv_path:
                self._send_json(400, {"ok": False, "error": "csv_path is required"})
                return
            # Restrict to local filesystem paths; this is a local app.
            p = Path(csv_path).expanduser().resolve()
            manifest = state.manager.import_csv_as_session(
                p,
                sampling_rate_hz=sr,
                source_name=str(body.get("source_name", "Imported CSV")),
                participant_pseudonym=str(body.get("participant_pseudonym", "participant_001")),
                task_description=str(body.get("task_description", "Imported dataset")),
                notes=str(body.get("notes", "")),
            )
            self._send_json(200, {"ok": True, "manifest": manifest.to_dict()})
            return

        if path == "/api/experiments/integrity":
            exp_id = str(body.get("experiment_id") or "").strip()
            if not exp_id:
                self._send_json(400, {"ok": False, "error": "experiment_id is required"})
                return
            report = state.manager.integrity_check(exp_id)
            self._send_json(200, {"ok": True, "report": report})
            return

        self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})

    def _serve_static(self, path: str) -> None:
        # Serve the single-page UI.
        ui_dir = Path(__file__).resolve().parent / "ui"
        if path == "/":
            path = "/index.html"
        # prevent traversal
        rel = path.lstrip("/")
        target = (ui_dir / rel).resolve()
        if ui_dir not in target.parents and target != ui_dir:
            self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden")
            return
        if not target.exists() or not target.is_file():
            # SPA fallback
            target = ui_dir / "index.html"
        content_type = "text/plain; charset=utf-8"
        if target.suffix == ".html":
            content_type = "text/html; charset=utf-8"
        elif target.suffix == ".css":
            content_type = "text/css; charset=utf-8"
        elif target.suffix == ".js":
            content_type = "application/javascript; charset=utf-8"
        elif target.suffix == ".json":
            content_type = "application/json; charset=utf-8"
        elif target.suffix == ".png":
            content_type = "image/png"
        body = target.read_bytes()
        self._send_bytes(200, content_type, body)


def run_server(host: str = "127.0.0.1", port: int = 8765, data_root: Optional[str] = None) -> None:
    global STATE
    root = Path(data_root).expanduser().resolve() if data_root else (Path.cwd() / "nsc_data").resolve()
    STATE = NSCState(root)
    server = ThreadingHTTPServer((host, port), NSCHandler)
    actual_host, actual_port = server.server_address
    print(f"Neural Signal Catcher (NSC) {__version__}")
    print(f"Data root: {root}")
    print(f"Server: http://{actual_host}:{actual_port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            with STATE.lock:
                src = STATE.source
            if src is not None and src.state in (AcquisitionState.RUNNING, AcquisitionState.PAUSED):
                src.stop()
        except Exception:
            pass
        server.server_close()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Neural Signal Catcher (NSC) - local research prototype")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind (default: 8765)")
    parser.add_argument("--data-root", default=None, help="Data directory (default: ./nsc_data)")
    args = parser.parse_args(argv)
    run_server(host=args.host, port=args.port, data_root=args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
