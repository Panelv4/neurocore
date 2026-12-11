from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from nsc.processing.spectral import DEFAULT_BANDS, compute_psd_welch


FEATURE_DEFINITIONS: Dict[str, str] = {
    "mean": "Arithmetic mean of signal amplitude over the window (units: signal units, e.g. uV).",
    "variance": "Population variance of signal amplitude over the window (units: signal units^2).",
    "std": "Population standard deviation (sqrt of variance) (units: signal units).",
    "rms": "Root mean square amplitude: sqrt(mean(x^2)) (units: signal units).",
    "peak_to_peak": "max(x) - min(x) over the window (units: signal units).",
    "signal_power": "Mean square amplitude: mean(x^2) (units: signal units^2). Time-domain power proxy.",
    "zero_crossing_rate": "Fraction of consecutive-sample sign changes (dimensionless).",
    "spectral_entropy": "Normalized Shannon entropy of PSD power distribution (0-1). Higher = flatter spectrum.",
    "band_power_*": "Integrated PSD power within a frequency band (units^2/Hz integrated per PSD method).",
    "relative_band_power_*": "Band power divided by sum of configured band powers (0-1 ratio).",
}


def _safe_array(data: np.ndarray) -> np.ndarray:
    x = np.array(data, dtype=np.float64, copy=False)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.ndim != 2:
        raise ValueError("data must be 1D or 2D (channels x samples)")
    return x


def spectral_entropy(psd: np.ndarray, eps: float = 1e-12) -> float:
    """Normalized Shannon entropy of a PSD (1D, non-negative)."""
    p = np.asarray(psd, dtype=np.float64).ravel()
    if p.size == 0:
        return 0.0
    p = np.where(np.isfinite(p) & (p > 0), p, 0.0)
    total = float(np.sum(p))
    if total <= eps:
        return 0.0
    prob = p / total
    prob = prob[prob > 0]
    ent = -float(np.sum(prob * np.log2(prob)))
    max_ent = np.log2(len(p)) if len(p) > 1 else 1.0
    return float(ent / max_ent) if max_ent > 0 else 0.0


def extract_features(
    data: np.ndarray,
    sampling_rate_hz: int,
    channel_names: Optional[List[str]] = None,
    channel_types: Optional[List[str]] = None,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    include_spectral: bool = True,
) -> Dict[str, object]:
    """Extract numerical features from 1D/2D (channels x samples) signal.

    Returns a dict with per-channel features and metadata. No psychological labels.
    """
    x = _safe_array(data)
    sr = int(sampling_rate_hz)
    if sr <= 0:
        raise ValueError("sampling_rate_hz must be > 0")
    n_ch, n = x.shape
    names = channel_names or [f"ch_{i}" for i in range(n_ch)]
    if len(names) < n_ch:
        names = list(names) + [f"ch_{i}" for i in range(len(names), n_ch)]
    types = channel_types or ["unknown"] * n_ch
    if len(types) < n_ch:
        types = list(types) + ["unknown"] * (n_ch - len(types))
    bands = dict(bands or DEFAULT_BANDS)

    # Precompute PSD for spectral features if possible.
    psd_result = None
    psd_error = None
    if include_spectral and n >= 8:
        try:
            psd_result, _ = compute_psd_welch(x, sr)
        except Exception as e:
            psd_error = str(e)

    rows = []
    for i in range(n_ch):
        ch = x[i]
        mean = float(np.mean(ch)) if n else 0.0
        var = float(np.var(ch)) if n else 0.0  # population variance
        std = float(np.std(ch)) if n else 0.0
        rms = float(np.sqrt(np.mean(np.square(ch)))) if n else 0.0
        ptp = float(np.max(ch) - np.min(ch)) if n else 0.0
        power = float(np.mean(np.square(ch))) if n else 0.0
        if n > 1:
            signs = np.sign(ch)
            signs[signs == 0] = 1
            zcr = float(np.mean(signs[1:] != signs[:-1]))
        else:
            zcr = 0.0

        feat = {
            "channel_index": i,
            "channel_name": names[i],
            "channel_type": types[i],
            "n_samples": n,
            "duration_s": n / sr if sr else 0.0,
            "mean": mean,
            "variance": var,
            "std": std,
            "rms": rms,
            "peak_to_peak": ptp,
            "signal_power": power,
            "zero_crossing_rate": zcr,
        }

        if psd_result is not None and psd_result.psd.ndim == 2 and i < psd_result.psd.shape[0]:
            ch_psd = psd_result.psd[i]
            feat["spectral_entropy"] = spectral_entropy(ch_psd)
            band_powers = {}
            for bname, (lo, hi) in bands.items():
                hi_c = min(float(hi), sr / 2.0 - 0.1)
                lo_c = float(lo)
                if hi_c <= lo_c:
                    band_powers[bname] = 0.0
                    continue
                mask = (psd_result.freqs_hz >= lo_c) & (psd_result.freqs_hz <= hi_c)
                # integrate with trapezoid for explicitness
                if np.any(mask):
                    # NumPy 2.0+: trapezoid; older: trapz
                    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
                    band_powers[bname] = float(trapz(ch_psd[mask], psd_result.freqs_hz[mask]))
                else:
                    band_powers[bname] = 0.0
            total_bp = sum(band_powers.values())
            for bname, bp in band_powers.items():
                feat[f"band_power_{bname}"] = bp
                feat[f"relative_band_power_{bname}"] = (bp / total_bp) if total_bp > 0 else 0.0
            feat["total_band_power"] = total_bp
        else:
            feat["spectral_entropy"] = None
            for bname in bands:
                feat[f"band_power_{bname}"] = None
                feat[f"relative_band_power_{bname}"] = None
            feat["total_band_power"] = None
        rows.append(feat)

    return {
        "sampling_rate_hz": sr,
        "n_channels": n_ch,
        "n_samples": n,
        "bands": {k: [float(v[0]), float(v[1])] for k, v in bands.items()},
        "features": rows,
        "definitions": FEATURE_DEFINITIONS,
        "psd_error": psd_error,
        "notes": (
            "Features are numerical signal descriptors only. No cognitive/emotional/memory labels "
            "are inferred. Variance/std are population (ddof=0)."
        ),
    }
