import json
from pathlib import Path

import numpy as np

from nsc.experiments import EventMarker, ExperimentManager, SessionManifest, utc_now_iso
from nsc.storage import export_bids_inspired_bundle, export_session_csv_bundle


def _make_manifest():
    return SessionManifest(
        experiment_id="",
        created_at_utc=utc_now_iso(),
        participant_pseudonym="participant_test",
        task_description="Synthetic test session",
        source_type="synthetic_nsc",
        source_name="NSC Simulated Signal",
        board_id=None,
        sampling_rate_hz=250,
        data_origin="synthetic_nsc",
        channel_config=[
            {"row_index": 0, "name": "Fz", "type": "eeg", "units": "uV"},
            {"row_index": 1, "name": "Cz", "type": "eeg", "units": "uV"},
            {"row_index": 2, "name": "timestamp_s", "type": "timestamp", "units": "s"},
            {"row_index": 3, "name": "marker", "type": "marker", "units": "n/a"},
        ],
        timestamp_channel=2,
        marker_channel=3,
        status="created",
    )


def test_experiment_persistence_and_reload(tmp_path: Path):
    m = ExperimentManager(tmp_path)
    manifest = m.create_session(_make_manifest())
    exp_id = manifest.experiment_id
    assert (tmp_path / "experiments" / exp_id / "manifest.json").exists()

    # save raw
    data = np.vstack([
        np.random.randn(500),
        np.random.randn(500),
        np.linspace(0, 2, 500),
        np.zeros(500),
    ])
    headers = ["Fz", "Cz", "timestamp_s", "marker"]
    m.save_raw_csv(exp_id, data, row_headers=headers, timestamp_channel=2, marker_channel=3)
    m.save_events(exp_id, [EventMarker(timestamp_s=0.5, label="stim", value=1.0)])

    loaded = m.load_manifest(exp_id)
    assert loaded.experiment_id == exp_id
    assert loaded.participant_pseudonym == "participant_test"
    assert loaded.sampling_rate_hz == 250

    raw, raw_headers = m.load_raw_csv(exp_id)
    assert raw.shape == (4, 500)
    assert raw_headers == headers
    np.testing.assert_allclose(raw[2], data[2])

    events = m.load_events(exp_id)
    assert len(events) == 1
    assert events[0].label == "stim"

    sessions = m.list_sessions()
    assert any(s["experiment_id"] == exp_id for s in sessions)


def test_integrity_check(tmp_path: Path):
    m = ExperimentManager(tmp_path)
    manifest = m.create_session(_make_manifest())
    exp_id = manifest.experiment_id
    data = np.vstack([
        np.random.randn(100),
        np.random.randn(100),
        np.linspace(0, 1, 100),
        np.zeros(100),
    ])
    m.save_raw_csv(exp_id, data, row_headers=["Fz", "Cz", "timestamp_s", "marker"], timestamp_channel=2, marker_channel=3)
    report = m.integrity_check(exp_id)
    assert report["ok"] is True
    names = {c["name"]: c["ok"] for c in report["checks"]}
    assert names["manifest_exists"] is True
    assert names["raw_exists"] is True
    assert names["raw_loadable"] is True


def test_import_csv(tmp_path: Path):
    # create a CSV
    csv_path = tmp_path / "input.csv"
    csv_path.write_text("ch1,ch2,timestamp_s\n1,2,0.0\n3,4,0.1\n5,6,0.2\n", encoding="utf-8")
    m = ExperimentManager(tmp_path / "store")
    manifest = m.import_csv_as_session(csv_path, sampling_rate_hz=10, task_description="imported")
    assert manifest.data_origin == "imported_file"
    raw, headers = m.load_raw_csv(manifest.experiment_id)
    assert raw.shape == (3, 3)
    assert "timestamp_s" in headers


def test_export_bundles(tmp_path: Path):
    m = ExperimentManager(tmp_path)
    manifest = m.create_session(_make_manifest())
    exp_id = manifest.experiment_id
    data = np.vstack([np.random.randn(50), np.random.randn(50), np.linspace(0, 1, 50), np.zeros(50)])
    m.save_raw_csv(exp_id, data, row_headers=["Fz", "Cz", "timestamp_s", "marker"], timestamp_channel=2, marker_channel=3)
    m.save_events(exp_id, [EventMarker(timestamp_s=0.1, label="mark", value=1.0)])

    csv_bundle = export_session_csv_bundle(m, exp_id)
    assert (csv_bundle / "manifest.json").exists()
    assert (csv_bundle / "raw.csv").exists()
    assert (csv_bundle / "README.txt").exists()

    bids = export_bids_inspired_bundle(m, exp_id)
    assert (bids / "dataset_description.json").exists()
    assert (bids / "participants.tsv").exists()
    # find channels/events/sidecar
    channels = list(bids.rglob("*_channels.tsv"))
    events = list(bids.rglob("*_events.tsv"))
    sidecars = list(bids.rglob("*_eeg.json"))
    assert len(channels) == 1
    assert len(events) == 1
    assert len(sidecars) == 1
    # manifest JSON should mention non-BIDS caveat
    desc = json.loads((bids / "dataset_description.json").read_text(encoding="utf-8"))
    assert "not fully BIDS-compliant" in desc["Name"]
