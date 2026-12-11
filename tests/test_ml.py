import numpy as np

from nsc.ml.pipeline import run_demo_pipeline, generate_synthetic_labeled_windows, train_test_split


def test_synthetic_dataset_shapes_and_labels():
    X, y, meta = generate_synthetic_labeled_windows(n_per_class=10, sampling_rate_hz=250, window_s=2.0, n_channels=4, seed=1)
    assert X.shape == (20, 4, 500)
    assert y.shape == (20,)
    assert set(y.tolist()) == {0, 1}
    assert meta["dataset_type"] == "synthetic_generated"
    assert "NOT a mental state" in meta["label_definition"]["0"]


def test_train_test_split_stratified_and_disjoint():
    X = np.arange(40).reshape(20, 2)
    y = np.array([0] * 10 + [1] * 10)
    split = train_test_split(X, y, test_size=0.3, seed=42)
    assert len(np.intersect1d(split["train_idx"], split["test_idx"])) == 0
    # both classes present in train and test
    assert set(split["y_train"].tolist()) == {0, 1}
    assert set(split["y_test"].tolist()) == {0, 1}


def test_demo_pipeline_runs_and_reports_metrics():
    report = run_demo_pipeline(seed=42)
    assert report["status"] == "ok"
    for k in ("accuracy", "precision", "recall", "f1"):
        assert 0.0 <= report["metrics"]["test"][k] <= 1.0
    assert report["confusion_matrix"]["labels"] == [0, 1]
    assert len(report["confusion_matrix"]["test"]) == 2
    # On this synthetic pattern task, model should beat random-ish baseline by a margin
    assert report["metrics"]["test"]["accuracy"] >= 0.7
    # No leakage: scaler is fit inside run; report notes mention it
    assert any("Scaler fit on training data only" in n for n in report["notes"])
