import numpy as np

from nsc.features import extract_features


def test_extract_features_basic_stats():
    sr = 250
    t = np.arange(sr * 2) / sr
    sig = 10.0 * np.sin(2 * np.pi * 10 * t)  # mean ~0, RMS = 10/sqrt(2)
    result = extract_features(sig[np.newaxis, :], sr, channel_names=["Fz"], include_spectral=True)
    f = result["features"][0]
    assert abs(f["mean"]) < 0.1
    assert abs(f["rms"] - (10.0 / np.sqrt(2))) < 0.2
    assert abs(f["signal_power"] - 50.0) < 1.0
    assert f["spectral_entropy"] is not None
    assert 0.0 <= f["spectral_entropy"] <= 1.0
    assert f["relative_band_power_alpha"] > f["relative_band_power_delta"]


def test_extract_features_multichannel():
    sr = 250
    t = np.arange(sr * 2) / sr
    data = np.vstack([
        10 * np.sin(2 * np.pi * 10 * t),
        5 * np.sin(2 * np.pi * 20 * t),
    ])
    result = extract_features(data, sr, channel_names=["C3", "C4"], channel_types=["eeg", "eeg"])
    assert len(result["features"]) == 2
    assert result["features"][0]["channel_name"] == "C3"
    assert result["features"][1]["channel_name"] == "C4"
    # C3 should have more alpha relative power, C4 more beta
    assert result["features"][0]["relative_band_power_alpha"] > result["features"][1]["relative_band_power_alpha"]
    assert result["features"][1]["relative_band_power_beta"] > result["features"][0]["relative_band_power_beta"]


def test_extract_features_definitions_present():
    sr = 250
    data = np.random.randn(1, 500)
    result = extract_features(data, sr)
    assert "definitions" in result
    assert "mean" in result["definitions"]
    assert "spectral_entropy" in result["definitions"]
