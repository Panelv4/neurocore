import json
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
import urllib.request

import numpy as np

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS, observation_schema
from neurocore.storage.dataset_store import DatasetStore, sha256_json
from neurocore.evaluation.runner import run_comparison_experiment, generate_dataset, _make_held_out_config
from neurocore.api.server import Handler, NeuroCoreState
import neurocore.api.server as server_mod


def test_observation_has_no_forbidden_or_label_fields():
    cfg = NetworkConfig(n_excitatory=30, n_inhibitory=10, duration_ms=120, seed=1)
    sim = Simulator(cfg)
    trial = sim.run_trial("secretword", "t1", trial_seed=123)
    obs = export_observation(trial, modality="extracellular_sim")
    for k in FORBIDDEN_FIELDS:
        assert k not in obs
    # explicit label/identity leakage checks
    assert "stimulus" not in obs
    assert "stimulus_label" not in obs
    assert "label" not in obs
    assert "trial_seed" not in obs
    assert "seed" not in obs
    # no string value equal to the stimulus
    def walk(x):
        if isinstance(x, dict):
            for kk, vv in x.items():
                yield kk
                yield from walk(vv)
        elif isinstance(x, (list, tuple)):
            for vv in x:
                yield from walk(vv)
        elif isinstance(x, np.ndarray):
            # numeric arrays cannot contain the stimulus label
            return
        else:
            yield x
    for v in walk(obs):
        if isinstance(v, (str, bytes)):
            assert v != "secretword"


def test_observation_schema_declares_forbidden_fields():
    schema = observation_schema("extracellular_sim")
    assert "forbidden_fields" in schema
    assert "stimulus_label" in schema["forbidden_fields"]
    assert "weights" in schema["forbidden_fields"]


def test_dataset_store_integrity_roundtrip(tmp_path: Path):
    store = DatasetStore(tmp_path)
    cfg = NetworkConfig(n_excitatory=20, n_inhibitory=5, duration_ms=100, seed=2)
    ds = generate_dataset(cfg, ["a", "b"], repeats=2, modality="extracellular_sim", seed=2)
    manifest = {"schema_version": "1.0", "stimuli": ["a", "b"], "modality": "extracellular_sim", "config": cfg.to_dict()}
    saved = store.save_dataset(manifest, ds["observations"], ds["labels"], name="test_ds")
    loaded = store.load_dataset("test_ds", verify=True)
    verification = store.verify_dataset(loaded)
    assert verification["ok"] is True
    assert loaded["n_records"] == 4
    assert len(loaded["observations"]) == 4

    # export/import
    export_dir = tmp_path / "export"
    out = store.export_dataset("test_ds", export_dir)
    assert out.exists()
    imported = store.import_dataset(out)
    assert imported["verification"]["ok"] is True

    # tamper detection
    tampered = json.loads(out.read_text())
    tampered["labels"][0] = "TAMPERED"
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered))
    try:
        store.import_dataset(tampered_path)
        assert False, "tampered dataset should have been rejected"
    except ValueError as e:
        assert "integrity" in str(e).lower()


def test_held_out_config_differs_from_base():
    base = NetworkConfig(n_excitatory=80, n_inhibitory=20, duration_ms=300, seed=42, noise_std_mv=0.8)
    held = _make_held_out_config(base, seed=999)
    assert held.seed != base.seed
    # at least one structural/noise parameter should differ (deterministic)
    differs = (
        held.n_excitatory != base.n_excitatory or
        held.n_inhibitory != base.n_inhibitory or
        abs(held.noise_std_mv - base.noise_std_mv) > 1e-9
    )
    assert differs


def test_runner_reports_evaluation_mode_and_records():
    cfg = NetworkConfig(n_excitatory=30, n_inhibitory=10, duration_ms=120, seed=5)
    report = run_comparison_experiment(cfg, ["cat", "dog"], modality="extracellular_sim", repeats_train=2, repeats_test=2, seed=5, evaluation_mode="held_out_config")
    assert report["evaluation_mode"] == "held_out_config"
    assert report["config"]["seed"] != report["test_config"]["seed"]
    assert len(report["trial_records"]) == 8
    assert any(r["split"] == "test" for r in report["trial_records"])
    assert "HELD-OUT-CONFIG" in " ".join(report["notes"])


def test_deterministic_replay_same_seed():
    cfg = NetworkConfig(n_excitatory=30, n_inhibitory=10, duration_ms=120, seed=9)
    sim = Simulator(cfg)
    a = sim.run_trial("cat", "t1", trial_seed=77)
    b = sim.run_trial("cat", "t1b", trial_seed=77)
    assert np.array_equal(a.spike_counts, b.spike_counts)
    assert np.allclose(a.population_rate_hz, b.population_rate_hz)


def test_api_smoke_endpoints(tmp_path: Path):
    # set up isolated state
    server_mod.STATE = NeuroCoreState(tmp_path / "data")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]

    # helper to make one request at a time (handle_request handles one)
    def call(method, path, payload=None):
        th = threading.Thread(target=srv.handle_request)
        th.daemon = True
        th.start()
        url = f"http://127.0.0.1:{port}{path}"
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=30) as resp:
            status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
        th.join(timeout=5)
        return status, body

    try:
        status, body = call("GET", "/api/status")
        assert status == 200
        assert body["ok"] is True

        status, body = call("POST", "/api/simulate", {
            "stimulus": "cat", "model": "lif", "n_excitatory": 20, "n_inhibitory": 5,
            "duration_ms": 100, "seed": 1, "modality": "extracellular_sim"
        })
        assert body["ok"] is True
        assert "observation_summary" in body
        assert "stimulus_label" not in body["observation_summary"]

        status, body = call("POST", "/api/datasets/generate", {
            "stimuli": "cat,dog", "modality": "extracellular_sim", "repeats": 2,
            "n_excitatory": 20, "n_inhibitory": 5, "duration_ms": 100, "seed": 2, "name": "apitest"
        })
        assert body["ok"] is True
        assert body["saved"]["dataset_id"] == "apitest"

        status, body = call("GET", "/api/datasets")
        assert body["ok"] is True
        assert any(d["dataset_id"] == "apitest" for d in body["datasets"])

        status, body = call("GET", "/api/datasets/get?id=apitest")
        assert body["ok"] is True
        assert body["dataset"]["verification"]["ok"] is True

        status, body = call("POST", "/api/experiment/run", {
            "stimuli": "cat,dog", "modality": "extracellular_sim", "repeats_train": 2, "repeats_test": 1,
            "n_excitatory": 20, "n_inhibitory": 5, "duration_ms": 100, "seed": 3, "evaluation_mode": "held_out_config"
        })
        assert body["ok"] is True
        assert body["report"]["evaluation_mode"] == "held_out_config"
        exp_id = body["report"]["experiment_id"]

        status, body = call("GET", "/api/experiments")
        assert any(e["experiment_id"] == exp_id for e in body["experiments"])
    finally:
        srv.server_close()
