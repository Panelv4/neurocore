from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .filters import ProcessingStep


def _require_brainflow():
    try:
        from brainflow.data_filter import DataFilter, WindowOperations
    except Exception as e:  # pragma: no cover
        raise RuntimeError("BrainFlow is required for spectral analysis.") from e
    return DataFilter, WindowOperations


@dataclass
class PSDResult:
    freqs_hz: np.ndarray
    psd: np.ndarray  # (n_channels, n_freqs) or (n_freqs,)
    nfft: int
    overlap: int
    window: str
    sampling_rate_hz: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "nfft": self.nfft,
            "overlap": self.overlap,
            "window": self.window,
            "sampling_rate_hz": self.sampling_rate_hz,
            "n_freqs": int(self.freqs_hz.shape[0]),
            "freq_min_hz": float(self.freqs_hz[0]) if self.freqs_hz.size else None,
            "freq_max_hz": float(self.freqs_hz[-1]) if self.freqs_hz.size else None,
        }


def compute_psd_welch(
    data: np.ndarray,
    sampling_rate_hz: int,
    nfft: Optional[int] = None,
    overlap: Optional[int] = None,
    window: str = "hanning",
) -> Tuple[PSDResult, ProcessingStep]:
    """Compute Welch PSD for 1D or 2D (channels x samples) signal.

    Returns PSDResult with freqs_hz and psd arrays. Does not modify input.
    """
    DataFilter, WindowOperations = _require_brainflow()
    sr = int(sampling_rate_hz)
    if sr <= 0:
        raise ValueError("sampling_rate_hz must be > 0")
    win_map = {
        "hanning": WindowOperations.HANNING.value,
        "hamming": WindowOperations.HAMMING.value,
        "blackman_harris": WindowOperations.BLACKMAN_HARRIS.value,
        "no_window": WindowOperations.NO_WINDOW.value,
    }
    key = window.lower().strip()
    if key not in win_map:
        raise ValueError(f"Unsupported window: {window}")

    x = np.array(data, dtype=np.float64, copy=True)
    if nfft is None:
        nfft = int(DataFilter.get_nearest_power_of_two(sr))
        # Use 2*nfft like BrainFlow bandpower does for better resolution; but keep >= segment length reasonable.
        # We'll pick max(256, nfft) bounded by data length.
        nfft = max(256, nfft)
    nfft = int(nfft)
    if overlap is None:
        overlap = nfft // 2
    overlap = int(overlap)
    if overlap >= nfft:
        raise ValueError("overlap must be < nfft")

    def _one(ch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if ch.shape[0] < nfft:
            raise ValueError(
                f"Not enough samples for PSD: got {ch.shape[0]}, need at least nfft={nfft}. "
                "Collect a longer window."
            )
        # BrainFlow returns (amplitude/psd_values, frequencies)
        return DataFilter.get_psd_welch(ch, nfft, overlap, sr, win_map[key])

    if x.ndim == 1:
        psd_vals, freqs = _one(x)
        freqs = np.asarray(freqs, dtype=np.float64)
        psd = np.asarray(psd_vals, dtype=np.float64)
    elif x.ndim == 2:
        psds = []
        freqs = None
        for i in range(x.shape[0]):
            p, f = _one(x[i])
            freqs = np.asarray(f, dtype=np.float64)
            psds.append(np.asarray(p, dtype=np.float64))
        psd = np.vstack(psds) if psds else np.zeros((0, 0), dtype=np.float64)
    else:
        raise ValueError("data must be 1D or 2D")

    result = PSDResult(
        freqs_hz=np.asarray(freqs, dtype=np.float64),
        psd=np.asarray(psd, dtype=np.float64),
        nfft=nfft,
        overlap=overlap,
        window=key,
        sampling_rate_hz=sr,
    )
    step = ProcessingStep(
        "psd_welch",
        {"nfft": nfft, "overlap": overlap, "window": key, "sampling_rate_hz": sr},
    )
    return result, step


def bandpower_from_psd(psd: PSDResult, low_hz: float, high_hz: float) -> float:
    """Integrate PSD over [low_hz, high_hz] for a 1D PSD result."""
    DataFilter, _ = _require_brainflow()
    if psd.psd.ndim != 1:
        raise ValueError("bandpower_from_psd expects a 1D PSD result")
    if low_hz < 0 or high_hz <= low_hz:
        raise ValueError("invalid band edges")
    # BrainFlow expects (ampls, freqs)
    return float(DataFilter.get_band_power((psd.psd, psd.freqs_hz), float(low_hz), float(high_hz)))


DEFAULT_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (2.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def compute_bandpowers(
    data: np.ndarray,
    sampling_rate_hz: int,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    apply_filter: bool = True,
) -> Tuple[Dict[str, object], ProcessingStep]:
    """Compute per-channel band powers using PSD integration.

    For each channel, computes Welch PSD then integrates power per band.
    This approach is explicit and works with smaller windows than
    BrainFlow's get_avg_band_powers (which enforces filter-settling edge guards).
    When window is too short for the selected nfft, returns an error payload.

    Returns a dict with per-channel results and metadata.
    """
    DataFilter, _ = _require_brainflow()
    sr = int(sampling_rate_hz)
    x = np.array(data, dtype=np.float64, copy=True)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.ndim != 2:
        raise ValueError("data must be 1D or 2D")
    bands = dict(bands or DEFAULT_BANDS)

    nfft = max(256, int(DataFilter.get_nearest_power_of_two(sr)))
    # Keep nfft <= window length when possible; else fail clearly.
    n = x.shape[1]
    if n < nfft:
        # fall back to nearest power of two <= n
        nfft2 = 1
        while nfft2 * 2 <= n:
            nfft2 *= 2
        if nfft2 < 8:
            raise ValueError(
                f"Not enough samples for bandpower/PSD: got {n}, need at least 8. "
                f"Collect a longer window."
            )
        nfft = nfft2
    overlap = nfft // 2

    # Optional simple preprocessing: detrend constant to avoid DC dominating.
    if apply_filter:
        from .filters import detrend_signal
        x, _ = detrend_signal(x, method="constant")

    # Compute PSD per channel
    psd_result, _ = compute_psd_welch(x, sr, nfft=nfft, overlap=overlap, window="hanning")

    per_channel = []
    for i in range(x.shape[0]):
        ch_psd = psd_result.psd[i]
        powers = {}
        for name, (lo, hi) in bands.items():
            hi_clamped = min(float(hi), sr / 2.0 - 0.1)
            lo_clamped = float(lo)
            if hi_clamped <= lo_clamped:
                powers[name] = 0.0
            else:
                # BrainFlow expects (ampls, freqs)
                powers[name] = float(
                    DataFilter.get_band_power((ch_psd, psd_result.freqs_hz), lo_clamped, hi_clamped)
                )
        total = sum(powers.values())
        rel = {k: (v / total if total > 0 else 0.0) for k, v in powers.items()}
        per_channel.append(
            {
                "channel_index": i,
                "absolute": powers,
                "relative": rel,
                "total_power": total,
            }
        )

    result = {
        "sampling_rate_hz": sr,
        "nfft": nfft,
        "overlap": overlap,
        "window": "hanning",
        "bands": {k: [float(v[0]), float(v[1])] for k, v in bands.items()},
        "channels": per_channel,
        "notes": (
            "Band powers computed by Welch PSD integration per channel. "
            "apply_filter=True applies constant detrend before PSD. "
            "Not a clinical diagnostic measure."
        ),
    }
    step = ProcessingStep(
        "bandpowers",
        {
            "bands": result["bands"],
            "nfft": nfft,
            "overlap": overlap,
            "window": "hanning",
            "apply_filter": bool(apply_filter),
            "sampling_rate_hz": sr,
        },
    )
    return result, step


def get_brainflow_bandpower_info(sampling_rate_hz: int, apply_filter: bool = True) -> Dict[str, object]:
    """Return BrainFlow's bandpower constraints for the given sampling rate.

    Useful for explaining minimum window requirements (edge settling + nfft).
    """
    DataFilter, _ = _require_brainflow()
    info = DataFilter.get_band_power_info(int(sampling_rate_hz), bool(apply_filter))
    # info may be a dict-like object
    if isinstance(info, dict):
        return info
    # fallback: try to read attributes
    out = {}
    for k in ("nfft", "frequency_resolution", "edge_samples", "minimum_samples", "edge_seconds"):
        if hasattr(info, k):
            out[k] = getattr(info, k)
    return out or {"raw": str(info)}
