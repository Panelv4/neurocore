from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, observation_schema
from neurocore.evaluation.runner import run_comparison_experiment, generate_dataset
from neurocore.evaluation.ablations import run_ablation_study, run_negative_control_shuffle, run_robustness_sweep
from neurocore.experiments.splits import generate_split_artifacts, save_split_artifacts, load_split_manifest, load_split_for_decoder, score_blind_predictions
from neurocore.measurement.recorder import get_modality_profile, MODALITY_PROFILES
from neurocore.measurement.registry import measurement_catalog
from neurocore.storage.dataset_store import DatasetStore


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


class NeuroCoreState:
    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.data_root.mkdir(parents=True, exist_ok=True)
        self.experiments_dir = self.data_root / "experiments"
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.datasets = DatasetStore(self.data_root)
        self.lock = threading.Lock()
        self.last_simulation: Optional[Dict[str, Any]] = None
        self.last_experiment: Optional[Dict[str, Any]] = None
        self._sim_cache: Dict[str, Any] = {}

    def save_experiment(self, report: Dict[str, Any]) -> str:
        exp_id = report.get("experiment_id") or f"exp_{uuid.uuid4().hex[:10]}"
        report["experiment_id"] = exp_id
        report["saved_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        path = self.experiments_dir / f"{exp_id}.json"
        path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
        return exp_id

    def list_experiments(self) -> List[Dict[str, Any]]:
        items = []
        for p in sorted(self.experiments_dir.glob("*.json"), reverse=True):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                items.append({
                    "experiment_id": d.get("experiment_id", p.stem),
                    "saved_at_utc": d.get("saved_at_utc"),
                    "modality": d.get("modality"),
                    "stimuli": d.get("stimuli"),
                    "n_train": d.get("n_train"),
                    "n_test": d.get("n_test"),
                    "status": d.get("status"),
                })
            except Exception:
                items.append({"experiment_id": p.stem, "error": "unreadable"})
        return items

    def load_experiment(self, exp_id: str) -> Dict[str, Any]:
        p = self.experiments_dir / f"{exp_id}.json"
        return json.loads(p.read_text(encoding="utf-8"))


STATE: Optional[NeuroCoreState] = None


def get_state() -> NeuroCoreState:
    global STATE
    if STATE is None:
        STATE = NeuroCoreState(Path(os.environ.get("NEUROCORE_DATA_ROOT", Path.cwd() / "neurocore_data")))
    return STATE


def _config_from_body(body: Dict[str, Any]) -> NetworkConfig:
    return NetworkConfig(
        n_excitatory=int(body.get("n_excitatory", 80)),
        n_inhibitory=int(body.get("n_inhibitory", 20)),
        dt_ms=float(body.get("dt_ms", 1.0)),
        duration_ms=int(body.get("duration_ms", 300)),
        seed=int(body.get("seed", 7)),
        model=str(body.get("model", "lif")),
        noise_std_mv=float(body.get("noise_std_mv", 0.8)),
    )


def _viz_payload(trial, obs: Dict[str, Any], max_neurons: int = 80, max_steps: int = 300) -> Dict[str, Any]:
    n = min(trial.n_neurons, max_neurons)
    n_steps = min(len(trial.time_ms), max_steps)
    # neuron positions (circle layout: exc inner, inh outer)
    positions = []
    exc_idx = [i for i in range(n) if int(trial.neuron_types[i]) == 0]
    inh_idx = [i for i in range(n) if int(trial.neuron_types[i]) == 1]
    def place(idxs, radius, cx=300, cy=260):
        for k, ni in enumerate(idxs):
            angle = 2 * np.pi * k / max(1, len(idxs))
            positions.append({
                "id": int(ni),
                "type": "exc" if int(trial.neuron_types[ni]) == 0 else "inh",
                "x": float(cx + radius * np.cos(angle)),
                "y": float(cy + radius * np.sin(angle)),
            })
    place(exc_idx, 150)
    place(inh_idx, 220)

    # edges (subsample for viz; from internal sim metadata, NOT from observation/decoder path)
    edges = []
    for e in (trial.metadata.get("viz_edges_sample") or []):
        if len(e) >= 3:
            pre, post, w = int(e[0]), int(e[1]), float(e[2])
            if pre < n and post < n:
                edges.append({"pre": pre, "post": post, "w": w})

    # spike raster (downsample neurons/steps)
    raster = []
    for i in range(n):
        times = trial.spike_times_ms[i]
        times = times[times <= trial.time_ms[n_steps - 1]] if len(times) else times
        raster.append({"neuron": i, "times_ms": [float(t) for t in times[:200]]})

    # membrane traces for a few neurons
    sample_neurons = list(range(min(6, n)))
    membrane = {}
    for ni in sample_neurons:
        membrane[str(ni)] = [float(v) for v in trial.membrane_mv[ni, :n_steps].tolist()[::max(1, n_steps // 300)]]

    # binned firing rate over time (population)
    pop = [float(v) for v in trial.population_rate_hz[:n_steps].tolist()[::max(1, n_steps // 300)]]
    lfp = [float(v) for v in trial.lfp_proxy_mv[:n_steps].tolist()[::max(1, n_steps // 300)]]
    time_axis = [float(v) for v in trial.time_ms[:n_steps].tolist()[::max(1, n_steps // 300)]]

    return {
        "positions": positions,
        "edges": edges,
        "raster": raster,
        "membrane_sample": membrane,
        "membrane_sample_neurons": sample_neurons,
        "population_rate_hz": pop,
        "lfp_proxy_mv": lfp,
        "time_ms": time_axis,
        "n_neurons_shown": n,
        "n_steps_shown": len(time_axis),
    }


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: Dict[str, Any]):
        body = json.dumps(payload, default=_json_default).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            d = json.loads(raw.decode("utf-8"))
            return d if isinstance(d, dict) else {"value": d}
        except Exception:
            return {}

    def _serve_static(self, path: str):
        ui_dir = Path(__file__).resolve().parent.parent / "ui"
        rel = path.lstrip("/") or "index.html"
        target = (ui_dir / rel).resolve()
        if ui_dir not in target.parents and target != ui_dir:
            self.send_error(403)
            return
        if not target.exists() or not target.is_file():
            target = ui_dir / "index.html"
        ctype = "text/plain; charset=utf-8"
        if target.suffix == ".html": ctype = "text/html; charset=utf-8"
        elif target.suffix == ".css": ctype = "text/css; charset=utf-8"
        elif target.suffix == ".js": ctype = "application/javascript; charset=utf-8"
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if " 200 " in (fmt % args):
            return
        super().log_message(fmt, *args)

    def do_GET(self):
        try:
            self._get()
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(e)})

    def do_POST(self):
        try:
            self._post()
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": str(e)})

    def _get(self):
        state = get_state()
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json(200, {"ok": True, "service": "neurocore"})
            return
        if path == "/api/status":
            with state.lock:
                last = state.last_experiment.get("experiment_id") if state.last_experiment else None
            self._send_json(200, {
                "ok": True,
                "service": "neurocore",
                "last_experiment_id": last,
                "modalities": list(MODALITY_PROFILES.keys()),
            })
            return
        if path == "/api/measurement_catalog":
            self._send_json(200, {"ok": True, "catalog": measurement_catalog(), "modalities": {k: {
                "name": v.name, "description": v.description, "allowed_measurements": v.allowed_measurements, "notes": v.notes
            } for k, v in MODALITY_PROFILES.items()}})
            return
        if path == "/api/experiments":
            self._send_json(200, {"ok": True, "experiments": state.list_experiments()})
            return
        if path == "/api/experiments/get":
            exp_id = (qs.get("id", [""])[0] or "").strip()
            if not exp_id:
                self._send_json(400, {"ok": False, "error": "id required"})
                return
            self._send_json(200, {"ok": True, "experiment": state.load_experiment(exp_id)})
            return
        if path == "/api/datasets":
            self._send_json(200, {"ok": True, "datasets": state.datasets.list_datasets(), "configs": state.datasets.list_configs()})
            return
        if path == "/api/splits":
            splits_dir = state.data_root / "splits"
            items = []
            if splits_dir.exists():
                for p in sorted(splits_dir.iterdir(), reverse=True):
                    if p.is_dir():
                        mf = p / "manifest.json"
                        if mf.exists():
                            try:
                                d = json.loads(mf.read_text(encoding="utf-8"))
                                items.append({
                                    "split_id": d.get("split_id", p.name),
                                    "created_at_utc": d.get("created_at_utc"),
                                    "modality": d.get("modality"),
                                    "stimuli": d.get("stimuli"),
                                    "evaluation_mode": d.get("evaluation_mode"),
                                    "counts": d.get("counts"),
                                })
                            except Exception:
                                items.append({"split_id": p.name, "error": "unreadable"})
            self._send_json(200, {"ok": True, "splits": items})
            return
        if path == "/api/splits/get":
            split_id = (qs.get("id", [""])[0] or "").strip()
            if not split_id:
                self._send_json(400, {"ok": False, "error": "id required"})
                return
            manifest = load_split_manifest(state.data_root, split_id)
            # decoder-safe preview: no sealed labels
            decoder_view = load_split_for_decoder(state.data_root, split_id)
            public = decoder_view["blind_test_public"]
            self._send_json(200, {
                "ok": True,
                "split": {
                    "manifest": manifest,
                    "train_n": len(decoder_view["train"].get("labels", [])),
                    "validation_n": len(decoder_view["validation"].get("labels", [])),
                    "blind_test_n": len(public.get("trial_ids", [])),
                    "blind_test_observation_keys": list((public.get("observations") or [{}])[0].keys())[:30],
                    "sealed_labels_included": False,
                    "note": "Blind test labels are stored separately (controller-only) and are not returned by this endpoint.",
                }
            })
            return
        if path == "/api/experiments/replay":
            exp_id = (qs.get("id", [""])[0] or "").strip()
            if not exp_id:
                self._send_json(400, {"ok": False, "error": "id required"})
                return
            exp = state.load_experiment(exp_id)
            replay = exp.get("replay_examples", [])
            self._send_json(200, {"ok": True, "experiment_id": exp_id, "replay_examples": replay, "n": len(replay)})
            return
        if path == "/api/datasets/get":
            ds_id = (qs.get("id", [""])[0] or "").strip()
            if not ds_id:
                self._send_json(400, {"ok": False, "error": "id required"})
                return
            ds = state.datasets.load_dataset(ds_id, verify=True)
            labels = ds.get("labels", [])
            # return manifest + small preview, not full observations (can be large)
            # Labels are controller metadata; do not return per-record labels in preview by default.
            from collections import Counter
            preview = {
                "dataset_id": ds.get("dataset_id"),
                "saved_at_utc": ds.get("saved_at_utc"),
                "manifest": ds.get("manifest"),
                "n_records": ds.get("n_records"),
                "label_counts": dict(Counter(labels)),
                "integrity": ds.get("integrity"),
                "verification": state.datasets.verify_dataset(ds),
                "observation_keys_preview": list((ds.get("observations") or [{}])[0].keys())[:30] if ds.get("observations") else [],
            }
            self._send_json(200, {"ok": True, "dataset": preview})
            return
        if path.startswith("/api/"):
            self._send_json(404, {"ok": False, "error": "not found"})
            return
        self._serve_static(path)

    def _post(self):
        state = get_state()
        parsed = urlparse(self.path)
        path = parsed.path
        body = self._read_json()

        if path == "/api/simulate":
            cfg = _config_from_body(body)
            stimulus = str(body.get("stimulus", "cat"))
            modality = str(body.get("modality", "extracellular_sim"))
            trial_seed = int(body.get("trial_seed", cfg.seed))

            sim = Simulator(cfg)
            trial = sim.run_trial(stimulus=stimulus, trial_id=f"sim_{uuid.uuid4().hex[:8]}", trial_seed=trial_seed)
            obs = export_observation(trial, modality=modality)

            # Build a safe summary (no label)
            viz = _viz_payload(trial, obs)
            obs_summary = {
                "modality": obs.get("modality"),
                "n_neurons": obs.get("n_neurons"),
                "dt_ms": obs.get("dt_ms"),
                "duration_ms": obs.get("duration_ms"),
                "n_spikes_total": int(np.sum(obs["spike_counts"])) if "spike_counts" in obs else None,
                "mean_rate_hz": float(np.mean(obs["mean_firing_rate_hz"])) if "mean_firing_rate_hz" in obs else None,
                "exc_inh_rate_hz": [float(x) for x in obs["excitatory_inhibitory_rate_hz"]] if "excitatory_inhibitory_rate_hz" in obs else None,
                "available_measurements": [k for k in obs.keys() if k != "measurement_profile"],
            }

            # Ground truth is returned to the UI for display ONLY as "experiment controller" info,
            # not as part of decoder observation. This is explicit.
            payload = {
                "ok": True,
                "controller_ground_truth": {"stimulus": stimulus, "trial_id": trial.trial_id},
                "observation_summary": obs_summary,
                "observation_schema": observation_schema(modality),
                "visualization": viz,
                "notes": [
                    "Visualization shows actual simulated data from this trial.",
                    "Observation summary is what the gateway exposes; ground truth is shown separately as controller info.",
                    "Decoder would NOT receive controller_ground_truth.",
                ],
            }
            with state.lock:
                state.last_simulation = payload
            self._send_json(200, payload)
            return

        if path == "/api/experiment/run":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            repeats_train = max(2, min(20, int(body.get("repeats_train", 6))))
            repeats_test = max(1, min(10, int(body.get("repeats_test", 3))))
            seed = int(body.get("seed", 42))
            evaluation_mode = str(body.get("evaluation_mode", "within_config"))

            report = run_comparison_experiment(
                config=cfg,
                stimuli=stimuli,
                modality=modality,
                repeats_train=repeats_train,
                repeats_test=repeats_test,
                seed=seed,
                evaluation_mode=evaluation_mode,
            )
            if not report.get("experiment_id"):
                report["experiment_id"] = f"exp_{uuid.uuid4().hex[:10]}"
            # Save
            state.save_experiment(report)
            with state.lock:
                state.last_experiment = report

            # return a compact report (remove large predictions arrays)
            compact = json.loads(json.dumps(report, default=_json_default))
            for name, r in compact.get("results", {}).items():
                r.pop("predictions", None)
            self._send_json(200, {"ok": True, "report": compact})
            return

        if path == "/api/datasets/generate":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            repeats = max(1, min(30, int(body.get("repeats", 5))))
            seed = int(body.get("seed", 42))
            name = str(body.get("name", "")).strip() or None
            ds = generate_dataset(cfg, stimuli=stimuli, repeats=repeats, modality=modality, seed=seed)
            manifest = {
                "schema_version": "1.0",
                "type": "neurocore_observation_dataset",
                "stimuli": stimuli,
                "modality": modality,
                "repeats": repeats,
                "seed": seed,
                "config": cfg.to_dict(),
                "created_at_unix": time.time(),
                "note": "Synthetic simulator-generated observations. No real brain data. Labels stored separately for evaluation; decoder must not receive labels before prediction.",
            }
            saved = state.datasets.save_dataset(manifest, ds["observations"], ds["labels"], name=name)
            # also save config for versioning
            cfg_record = state.datasets.save_config(saved["dataset_id"] + "_config", cfg.to_dict())
            self._send_json(200, {"ok": True, "saved": saved, "config_record": cfg_record})
            return

        if path == "/api/datasets/export":
            ds_id = str(body.get("id", "")).strip()
            if not ds_id:
                self._send_json(400, {"ok": False, "error": "id required"})
                return
            export_dir = state.data_root / "exports"
            out = state.datasets.export_dataset(ds_id, export_dir)
            self._send_json(200, {"ok": True, "exported_path": str(out)})
            return

        if path == "/api/datasets/import":
            raw_path = str(body.get("path", "")).strip()
            if not raw_path:
                self._send_json(400, {"ok": False, "error": "path required"})
                return
            p = Path(raw_path)
            if not p.is_absolute():
                p = (state.data_root / p).resolve()
            # safety: allow imports from data_root or cwd
            allowed_roots = [state.data_root.resolve(), Path.cwd().resolve()]
            if not any(str(p).startswith(str(r)) for r in allowed_roots):
                self._send_json(400, {"ok": False, "error": "import path must be within data root or workspace"})
                return
            result = state.datasets.import_dataset(p)
            self._send_json(200, {"ok": True, "imported": result})
            return

        if path == "/api/splits/generate":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            seed = int(body.get("seed", 42))
            n_train = max(1, min(30, int(body.get("n_train_per_class", 6))))
            n_val = max(1, min(20, int(body.get("n_val_per_class", 2))))
            n_test = max(1, min(20, int(body.get("n_test_per_class", 3))))
            evaluation_mode = str(body.get("evaluation_mode", "within_config"))
            held_out_cfg = None
            if evaluation_mode == "held_out_config":
                held_out_cfg = _make_held_out_config(cfg, seed=seed + 99991)
            bundle = generate_split_artifacts(
                config=cfg, stimuli=stimuli, modality=modality,
                n_train_per_class=n_train, n_val_per_class=n_val, n_test_per_class=n_test,
                seed=seed, evaluation_mode=evaluation_mode, held_out_config=held_out_cfg,
            )
            saved = save_split_artifacts(state.data_root, bundle)
            self._send_json(200, {"ok": True, "split": saved, "manifest": bundle["manifest"]})
            return

        if path == "/api/splits/score_blind":
            split_id = str(body.get("split_id", "")).strip()
            predictions = body.get("predictions") or []
            if not split_id:
                self._send_json(400, {"ok": False, "error": "split_id required"})
                return
            if not isinstance(predictions, list):
                self._send_json(400, {"ok": False, "error": "predictions must be a list"})
                return
            result = score_blind_predictions(state.data_root, split_id, predictions)
            self._send_json(200, {"ok": True, "result": result})
            return

        if path == "/api/experiment/ablation":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            repeats_train = max(2, min(20, int(body.get("repeats_train", 6))))
            repeats_test = max(1, min(10, int(body.get("repeats_test", 3))))
            seed = int(body.get("seed", 42))
            evaluation_mode = str(body.get("evaluation_mode", "within_config"))
            held_out_cfg = _make_held_out_config(cfg, seed=seed + 99991) if evaluation_mode == "held_out_config" else None
            report = run_ablation_study(
                config=cfg, stimuli=stimuli, modality=modality,
                repeats_train=repeats_train, repeats_test=repeats_test,
                seed=seed, evaluation_mode=evaluation_mode, held_out_config=held_out_cfg,
                n_boot=min(500, max(100, int(body.get("n_boot", 300)))),
            )
            report["experiment_id"] = f"ablation_{uuid.uuid4().hex[:10]}"
            report["type"] = "ablation"
            state.save_experiment(report)
            compact = json.loads(json.dumps(report, default=_json_default))
            self._send_json(200, {"ok": True, "report": compact})
            return

        if path == "/api/experiment/negative_control":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            repeats_train = max(2, min(20, int(body.get("repeats_train", 6))))
            repeats_test = max(1, min(10, int(body.get("repeats_test", 3))))
            seed = int(body.get("seed", 42))
            evaluation_mode = str(body.get("evaluation_mode", "within_config"))
            report = run_negative_control_shuffle(
                config=cfg, stimuli=stimuli, modality=modality,
                repeats_train=repeats_train, repeats_test=repeats_test,
                seed=seed, evaluation_mode=evaluation_mode,
                n_boot=min(500, max(100, int(body.get("n_boot", 300)))),
            )
            report["experiment_id"] = f"negctrl_{uuid.uuid4().hex[:10]}"
            report["type"] = "negative_control"
            state.save_experiment(report)
            compact = json.loads(json.dumps(report, default=_json_default))
            self._send_json(200, {"ok": True, "report": compact})
            return

        if path == "/api/experiment/robustness":
            cfg = _config_from_body(body)
            stimuli = body.get("stimuli") or ["cat", "dog", "sun"]
            if isinstance(stimuli, str):
                stimuli = [s.strip() for s in stimuli.split(",") if s.strip()]
            stimuli = [str(s) for s in stimuli][:10]
            modality = str(body.get("modality", "extracellular_sim"))
            repeats_train = max(2, min(12, int(body.get("repeats_train", 4))))
            repeats_test = max(1, min(8, int(body.get("repeats_test", 2))))
            seeds = body.get("seeds") or [1, 2, 3]
            if isinstance(seeds, str):
                seeds = [int(x.strip()) for x in seeds.split(",") if x.strip()]
            seeds = [int(x) for x in seeds][:5]
            noise_levels = body.get("noise_levels") or [0.5, 0.8, 1.2]
            if isinstance(noise_levels, str):
                noise_levels = [float(x.strip()) for x in noise_levels.split(",") if x.strip()]
            noise_levels = [float(x) for x in noise_levels][:5]
            held_out = bool(body.get("held_out", True))
            report = run_robustness_sweep(
                config=cfg, stimuli=stimuli, modality=modality,
                repeats_train=repeats_train, repeats_test=repeats_test,
                seeds=seeds, noise_levels=noise_levels, held_out=held_out,
                n_boot=min(300, max(50, int(body.get("n_boot", 100)))),
            )
            report["experiment_id"] = f"robust_{uuid.uuid4().hex[:10]}"
            report["type"] = "robustness"
            state.save_experiment(report)
            compact = json.loads(json.dumps(report, default=_json_default))
            self._send_json(200, {"ok": True, "report": compact})
            return

        self._send_json(404, {"ok": False, "error": "not found"})


def run_server(host: str = "127.0.0.1", port: int = 8787, data_root: Optional[str] = None):
    global STATE
    STATE = NeuroCoreState(Path(data_root).resolve() if data_root else (Path.cwd() / "neurocore_data").resolve())
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"NeuroCore server running on http://{host}:{port}")
    print(f"Data root: {STATE.data_root}")
    server.serve_forever()


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--data-root", default=None)
    args = p.parse_args()
    run_server(args.host, args.port, args.data_root)


if __name__ == "__main__":
    main()
