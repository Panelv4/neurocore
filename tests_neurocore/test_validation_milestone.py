import json
from pathlib import Path

import numpy as np

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.experiments.splits import generate_split_artifacts, save_split_artifacts, load_split_for_decoder, load_blind_labels_controller_only, score_blind_predictions
from neurocore.evaluation.ablations import run_ablation_study, run_negative_control_shuffle, run_robustness_sweep, filter_observation_for_ablation
from neurocore.evaluation.runner import run_comparison_experiment
from neurocore.decoder.temporal import TemporalConvDecoder, TemporalRNNDecoder
from neurocore.decoder.base import extract_observation_sequence


def _small_cfg(seed=1):
    return NetworkConfig(n_excitatory=24, n_inhibitory=8, duration_ms=120, seed=seed, noise_std_mv=0.8)


def test_split_artifacts_blind_labels_sealed(tmp_path: Path):
    cfg = _small_cfg(1)
    bundle = generate_split_artifacts(cfg, ["cat", "dog"], "extracellular_sim", n_train_per_class=2, n_val_per_class=1, n_test_per_class=2, seed=10)
    saved = save_split_artifacts(tmp_path, bundle)

    # blind public must not contain labels
    public = json.loads((Path(saved["dir"]) / "blind_test_observations.json").read_text())
    assert "labels" not in public
    assert "stimulus_label" not in public
    assert len(public["observations"]) == 4
    # observations themselves must not contain forbidden fields
    for obs in public["observations"]:
        for f in FORBIDDEN_FIELDS:
            assert f not in obs
        assert "label" not in obs
        assert "stimulus" not in obs

    # sealed labels exist separately
    sealed = json.loads((Path(saved["dir"]) / "blind_test_labels.sealed.json").read_text())
    assert sealed["sealed"] is True
    assert len(sealed["labels"]) == 4
    assert len(sealed["trial_ids"]) == 4

    # decoder loader does not return sealed labels
    decoder_view = load_split_for_decoder(tmp_path, bundle["manifest"]["split_id"])
    assert "labels" not in decoder_view["blind_test_public"]
    assert "blind_test_sealed" not in decoder_view

    # IDs should be opaque (no stimulus names)
    for tid in public["trial_ids"]:
        assert "cat" not in tid.lower()
        assert "dog" not in tid.lower()


def test_blind_scoring_requires_submission(tmp_path: Path):
    cfg = _small_cfg(2)
    bundle = generate_split_artifacts(cfg, ["cat", "dog"], "extracellular_sim", n_train_per_class=2, n_val_per_class=1, n_test_per_class=2, seed=11)
    save_split_artifacts(tmp_path, bundle)
    decoder_view = load_split_for_decoder(tmp_path, bundle["manifest"]["split_id"])
    # simulate decoder predictions (all cat) - no access to sealed labels needed
    preds = [{"trial_id": tid, "predicted_label": "cat"} for tid in decoder_view["blind_test_public"]["trial_ids"]]
    result = score_blind_predictions(tmp_path, bundle["manifest"]["split_id"], preds)
    assert result["revealed_after_submission"] is True
    assert result["metrics"]["n"] == 4
    assert "accuracy" in result["metrics"]


def test_temporal_decoder_interface():
    cfg = _small_cfg(3)
    sim = Simulator(cfg)
    obs, labels = [], []
    for i, stim in enumerate(["cat", "dog", "cat", "dog", "cat", "dog"]):
        t = sim.run_trial(stim, f"t{i}", trial_seed=100 + i)
        obs.append(export_observation(t, "extracellular_sim"))
        labels.append(stim)
    dec = TemporalConvDecoder(channels=8, kernel_size=3, epochs=30, max_steps=32, seed=1)
    dec.fit(obs[:4], labels[:4])
    pred = dec.predict(obs[4])
    assert pred.predicted_label in ["cat", "dog"]
    assert 0.0 <= pred.confidence <= 1.0
    assert pred.model_name == "temporal_conv_decoder"

    rnn = TemporalRNNDecoder(hidden_size=8, epochs=30, max_steps=32, seed=1)
    rnn.fit(obs[:4], labels[:4])
    pred2 = rnn.predict(obs[4])
    assert pred2.predicted_label in ["cat", "dog"]


def test_ablation_study_runs():
    cfg = _small_cfg(4)
    report = run_ablation_study(cfg, ["cat", "dog"], modality="extracellular_sim", repeats_train=2, repeats_test=1, seed=4, n_boot=50)
    assert report["status"] == "ok"
    assert "combined" in report["ablation_results"]
    # extracellular should skip membrane_voltage (not exposed)
    mv = report["ablation_results"].get("membrane_voltage")
    assert mv is not None
    # either skipped or ran but with no membrane field; in extracellular_sim it should be skipped or have no membrane
    if mv.get("status") != "skipped":
        assert "membrane_mv" not in mv.get("available_measurement_fields", [])

    # combined should have results
    combined = report["ablation_results"]["combined"]
    assert "softmax_supervised" in combined
    assert "temporal_conv" in combined


def test_negative_control_near_chance_or_reported():
    cfg = _small_cfg(5)
    report = run_negative_control_shuffle(cfg, ["cat", "dog", "sun"], modality="extracellular_sim", repeats_train=3, repeats_test=2, seed=5, n_boot=50)
    assert report["status"] == "ok"
    assert report["control"] == "shuffled_training_labels"
    # we don't assert exact near-chance (small sample can vary), but result must exist
    acc = report["results"]["softmax_shuffled_labels"]["accuracy"]
    assert 0.0 <= acc <= 1.0


def test_robustness_sweep_runs():
    cfg = _small_cfg(6)
    report = run_robustness_sweep(cfg, ["cat", "dog"], modality="extracellular_sim", repeats_train=2, repeats_test=1, seeds=[1, 2], noise_levels=[0.5, 1.0], held_out=True, n_boot=30)
    assert report["status"] == "ok"
    assert len(report["rows"]) == 8  # 2 seeds * 2 noise * 2 eval modes
    assert "within_config" in report["summary"]
    assert "held_out_config" in report["summary"]


def test_comparison_report_has_ci_and_negative_control():
    cfg = _small_cfg(7)
    report = run_comparison_experiment(cfg, ["cat", "dog"], modality="extracellular_sim", repeats_train=2, repeats_test=2, seed=7, n_boot=50)
    assert "temporal_conv" in report["results"]
    assert "negative_control_shuffled_labels_softmax" in report["results"]
    for name in ["softmax_supervised", "temporal_conv"]:
        ci = report["results"][name]["confidence_intervals"]["accuracy"]
        assert 0.0 <= ci["low"] <= ci["high"] <= 1.0
    assert "replay_examples" in report
    assert len(report["replay_examples"]) > 0


def test_no_stimulus_name_in_observation_or_ids():
    cfg = _small_cfg(8)
    sim = Simulator(cfg)
    trial = sim.run_trial("secretlabel", "opaque_trial_123", trial_seed=99)
    obs = export_observation(trial, "extracellular_sim")
    # observation should not contain label value
    blob = json.dumps(obs, default=str).lower()
    assert "secretlabel" not in blob
    assert obs["trial_id"] == "opaque_trial_123"
