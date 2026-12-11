from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ProcessingStep:
    name: str
    params: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        return {"name": self.name, "params": self.params}


def _require_brainflow():
    try:
        from brainflow.data_filter import DataFilter, FilterTypes, DetrendOperations, NoiseTypes
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "BrainFlow is required for this processing operation. Install with `pip install brainflow`."
        ) from e
    return DataFilter, FilterTypes, DetrendOperations, NoiseTypes


def detrend_signal(data: np.ndarray, method: str = "constant") -> Tuple[np.ndarray, ProcessingStep]:
    """Detrend a 1D or 2D (channels x samples) signal.

    method: 'constant' (remove mean) or 'linear'.
    """
    DataFilter, _, DetrendOperations, _ = _require_brainflow()
    out = np.array(data, dtype=np.float64, copy=True)
    method_norm = method.lower().strip()
    if method_norm == "constant":
        op = DetrendOperations.CONSTANT.value
    elif method_norm == "linear":
        op = DetrendOperations.LINEAR.value
    else:
        raise ValueError("method must be 'constant' or 'linear'")

    if out.ndim == 1:
        DataFilter.detrend(out, op)
    elif out.ndim == 2:
        for i in range(out.shape[0]):
            DataFilter.detrend(out[i], op)
    else:
        raise ValueError("data must be 1D or 2D")
    return out, ProcessingStep("detrend", {"method": method_norm})


def bandpass_filter(
    data: np.ndarray,
    sampling_rate_hz: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
    filter_type: str = "butterworth_zero_phase",
) -> Tuple[np.ndarray, ProcessingStep]:
    """Band-pass filter 1D or 2D (channels x samples) data. Does not modify input.

    Uses BrainFlow DataFilter.perform_bandpass (start_freq/stop_freq API).
    """
    DataFilter, FilterTypes, _, _ = _require_brainflow()
    if low_hz <= 0 or high_hz <= 0:
        raise ValueError("low_hz and high_hz must be > 0")
    if low_hz >= high_hz:
        raise ValueError("low_hz must be < high_hz")
    if order <= 0:
        raise ValueError("order must be > 0")
    sr = int(sampling_rate_hz)
    if sr <= 0:
        raise ValueError("sampling_rate_hz must be > 0")

    ft_map = {
        "butterworth": FilterTypes.BUTTERWORTH.value,
        "butterworth_zero_phase": FilterTypes.BUTTERWORTH_ZERO_PHASE.value,
        "bessel": FilterTypes.BESSEL.value,
        "bessel_zero_phase": FilterTypes.BESSEL_ZERO_PHASE.value,
        "chebyshev_type_1": FilterTypes.CHEBYSHEV_TYPE_1.value,
        "chebyshev_type_1_zero_phase": FilterTypes.CHEBYSHEV_TYPE_1_ZERO_PHASE.value,
    }
    key = filter_type.lower().strip()
    if key not in ft_map:
        raise ValueError(f"Unsupported filter_type: {filter_type}")

    out = np.array(data, dtype=np.float64, copy=True)
    if out.ndim == 1:
        DataFilter.perform_bandpass(out, sr, float(low_hz), float(high_hz), int(order), ft_map[key], 0.0)
    elif out.ndim == 2:
        for i in range(out.shape[0]):
            DataFilter.perform_bandpass(out[i], sr, float(low_hz), float(high_hz), int(order), ft_map[key], 0.0)
    else:
        raise ValueError("data must be 1D or 2D")

    return out, ProcessingStep(
        "bandpass",
        {
            "low_hz": float(low_hz),
            "high_hz": float(high_hz),
            "order": int(order),
            "filter_type": key,
            "sampling_rate_hz": sr,
        },
    )


def notch_filter(
    data: np.ndarray,
    sampling_rate_hz: int,
    noise_type: str = "fifty",
) -> Tuple[np.ndarray, ProcessingStep]:
    """Remove environmental line noise (50/60 Hz) using BrainFlow. Does not modify input."""
    DataFilter, _, _, NoiseTypes = _require_brainflow()
    sr = int(sampling_rate_hz)
    noise_map = {
        "fifty": NoiseTypes.FIFTY.value,
        "sixty": NoiseTypes.SIXTY.value,
        "fifty_and_sixty": NoiseTypes.FIFTY_AND_SIXTY.value,
    }
    key = noise_type.lower().strip()
    if key not in noise_map:
        raise ValueError("noise_type must be 'fifty', 'sixty', or 'fifty_and_sixty'")

    out = np.array(data, dtype=np.float64, copy=True)
    if out.ndim == 1:
        DataFilter.remove_environmental_noise(out, sr, noise_map[key])
    elif out.ndim == 2:
        for i in range(out.shape[0]):
            DataFilter.remove_environmental_noise(out[i], sr, noise_map[key])
    else:
        raise ValueError("data must be 1D or 2D")
    return out, ProcessingStep("notch", {"noise_type": key, "sampling_rate_hz": sr})


def baseline_correct(
    data: np.ndarray,
    sampling_rate_hz: int,
    baseline_start_s: float = 0.0,
    baseline_end_s: Optional[float] = None,
) -> Tuple[np.ndarray, ProcessingStep]:
    """Subtract mean of baseline window from each channel.

    baseline_end_s defaults to 0.2s (200ms) or end of signal if shorter.
    This is a simple, explicit baseline correction (mean subtraction over window).
    """
    out = np.array(data, dtype=np.float64, copy=True)
    sr = int(sampling_rate_hz)
    if sr <= 0:
        raise ValueError("sampling_rate_hz must be > 0")
    if out.ndim == 1:
        out = out[np.newaxis, :]
        squeeze = True
    elif out.ndim == 2:
        squeeze = False
    else:
        raise ValueError("data must be 1D or 2D")

    n = out.shape[1]
    if baseline_end_s is None:
        baseline_end_s = min(0.2, n / sr)
    s0 = max(0, int(round(float(baseline_start_s) * sr)))
    s1 = min(n, int(round(float(baseline_end_s) * sr)))
    if s1 <= s0:
        raise ValueError("baseline window is empty; check baseline_start_s/baseline_end_s")
    baseline = out[:, s0:s1].mean(axis=1, keepdims=True)
    out = out - baseline
    step = ProcessingStep(
        "baseline_correction",
        {
            "method": "mean_subtraction",
            "baseline_start_s": float(baseline_start_s),
            "baseline_end_s": float(baseline_end_s),
            "sampling_rate_hz": sr,
        },
    )
    if squeeze:
        return out[0], step
    return out, step


def segment_signal(
    data: np.ndarray,
    sampling_rate_hz: int,
    window_s: float,
    overlap_s: float = 0.0,
) -> Tuple[List[np.ndarray], ProcessingStep]:
    """Split 2D (channels x samples) or 1D data into fixed-length windows.

    Returns list of segments (each same shape as input except time dimension).
    """
    sr = int(sampling_rate_hz)
    if sr <= 0:
        raise ValueError("sampling_rate_hz must be > 0")
    win = int(round(float(window_s) * sr))
    ov = int(round(float(overlap_s) * sr))
    if win <= 0:
        raise ValueError("window_s must produce >= 1 sample")
    if ov < 0 or ov >= win:
        raise ValueError("overlap_s must be >= 0 and < window_s")

    x = np.array(data, dtype=np.float64, copy=True)
    if x.ndim == 1:
        n = x.shape[0]
        step_n = win - ov
        segments = [x[start:start + win].copy() for start in range(0, n - win + 1, step_n)]
    elif x.ndim == 2:
        n = x.shape[1]
        step_n = win - ov
        segments = [x[:, start:start + win].copy() for start in range(0, n - win + 1, step_n)]
    else:
        raise ValueError("data must be 1D or 2D")

    step = ProcessingStep(
        "segment",
        {
            "window_s": float(window_s),
            "overlap_s": float(overlap_s),
            "window_samples": win,
            "overlap_samples": ov,
            "sampling_rate_hz": sr,
            "n_segments": len(segments),
        },
    )
    return segments, step
