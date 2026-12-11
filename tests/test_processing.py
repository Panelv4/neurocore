import numpy as np
import pytest

from nsc.processing import (
    assess_signal_quality,
    bandpass_filter,
    baseline_correct,
    compute_bandpowers,
    compute_psd_welch,
    detrend_signal,
    notch_filter,
    segment_signal,
)


def _make_signal(sr=250, seconds=5):
    t = np.arange(int(sr * seconds)) / sr
    # 10 Hz alpha + 50 Hz line noise + DC
    sig = 30 * np.sin(2 * np.pi * 10 * t) + 5 * np.sin(2 * np.pi * 50 * t) + 100.0
    return sig.astype(np.float64), sr, t


def test_detrend_constant_removes_mean():
    sig, _, _ = _make_signal()
    out, step = detrend_signal(sig, "constant")
    assert step.name == "detrend"
    assert abs(float(np.mean(out))) < 1e-6
    # original not modified
    assert abs(float(np.mean(sig)) - 100.0) < 1e-6


def test_bandpass_preserves_alpha_and_reduces_dc_and_high_noise():
    sig, sr, _ = _make_signal()
    out, step = bandpass_filter(sig, sr, 1.0, 40.0)
    assert step.params["low_hz"] == 1.0
    # DC removed
    assert abs(float(np.mean(out))) < 5.0
    # alpha still present (amplitude should remain substantial)
    assert np.std(out) > 5.0
    # original unchanged
    assert abs(float(np.mean(sig)) - 100.0) < 1e-6


def test_notch_reduces_50hz_component():
    sig, sr, t = _make_signal()
    # compute power around 50Hz before/after via FFT
    out, step = notch_filter(sig, sr, "fifty")
    def band_amp(x):
        X = np.fft.rfft(x - np.mean(x))
        freqs = np.fft.rfftfreq(len(x), 1/sr)
        mask = (freqs > 48) & (freqs < 52)
        return float(np.max(np.abs(X[mask])))
    before = band_amp(sig)
    after = band_amp(out)
    assert after < before * 0.2


def test_baseline_correction():
    sig, sr, _ = _make_signal()
    sig = sig + 50.0
    out, step = baseline_correct(sig, sr, 0.0, 0.2)
    n = int(0.2 * sr)
    assert abs(float(np.mean(out[:n]))) < 1e-6
    assert step.name == "baseline_correction"


def test_segment_signal_2d():
    data = np.random.randn(3, 1000)
    segs, step = segment_signal(data, 250, window_s=1.0, overlap_s=0.5)
    assert step.params["n_segments"] == 7  # (1000-250)/(125)+1 = 7
    assert all(s.shape == (3, 250) for s in segs)


def test_psd_welch_returns_freqs_and_psd():
    sig, sr, _ = _make_signal()
    result, step = compute_psd_welch(sig, sr)
    assert result.freqs_hz.ndim == 1
    assert result.psd.ndim == 1
    assert result.freqs_hz.shape == result.psd.shape
    # peak near 10 Hz
    mask = (result.freqs_hz >= 5) & (result.freqs_hz <= 15)
    peak_freq = result.freqs_hz[mask][np.argmax(result.psd[mask])]
    assert 9.0 <= peak_freq <= 11.0


def test_bandpowers_returns_expected_bands():
    sig, sr, _ = _make_signal(seconds=5)
    # 2D (1 channel)
    out, _ = bandpass_filter(sig[np.newaxis, :], sr, 1.0, 45.0)
    bp, step = compute_bandpowers(out, sr, apply_filter=False)
    assert "channels" in bp
    assert len(bp["channels"]) == 1
    bands = bp["channels"][0]["absolute"]
    for name in ["delta", "theta", "alpha", "beta", "gamma"]:
        assert name in bands
        assert bands[name] >= 0
    # alpha should dominate
    assert bands["alpha"] > bands["delta"]


def test_quality_flags_flatline():
    flat = np.zeros((2, 500))
    q = assess_signal_quality(flat, ["a", "b"])
    assert q["overall"] in ("bad", "warn")
    assert any(ch["is_flatline"] for ch in q["channels"])


def test_quality_ok_for_normal_synthetic():
    sig, sr, _ = _make_signal(seconds=2)
    q = assess_signal_quality(sig[np.newaxis, :], ["Fz"])
    assert q["channels"][0]["quality"] in ("ok", "warn")
