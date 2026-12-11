from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np


@dataclass
class ChannelQuality:
    channel_index: int
    name: str
    n_samples: int
    rms: float
    peak_to_peak: float
    clipping_fraction: float
    flatline_fraction: float
    is_flatline: bool
    is_clipped: bool
    quality: str  # ok / warn / bad / unknown
    notes: List[str]

    def to_dict(self) -> Dict[str, object]:
        return {
            "channel_index": self.channel_index,
            "name": self.name,
            "n_samples": self.n_samples,
            "rms": self.rms,
            "peak_to_peak": self.peak_to_peak,
            "clipping_fraction": self.clipping_fraction,
            "flatline_fraction": self.flatline_fraction,
            "is_flatline": self.is_flatline,
            "is_clipped": self.is_clipped,
            "quality": self.quality,
            "notes": self.notes,
        }


def assess_signal_quality(
    data: np.ndarray,
    channel_names: Optional[List[str]] = None,
    clipping_abs_limit_uv: Optional[float] = None,
    flatline_std_threshold: float = 0.01,
    flatline_window_samples: int = 50,
) -> Dict[str, object]:
    """Compute simple heuristic signal-quality indicators.

    This is NOT a clinical artifact detector. It flags obvious numerical issues:
    - flatline (very low variance over windows)
    - clipping (values at/near configured absolute bounds)
    - too-short/empty data

    For synthetic BrainFlow data, clipping bounds are not known from the source;
    pass clipping_abs_limit_uv only when meaningful.
    """
    x = np.array(data, dtype=np.float64, copy=False)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.ndim != 2:
        raise ValueError("data must be 1D or 2D")

    n_ch, n = x.shape
    names = channel_names or [f"ch_{i}" for i in range(n_ch)]
    if len(names) < n_ch:
        names = list(names) + [f"ch_{i}" for i in range(len(names), n_ch)]

    results: List[ChannelQuality] = []
    for i in range(n_ch):
        ch = x[i]
        notes: List[str] = []
        if n == 0:
            results.append(
                ChannelQuality(i, names[i], 0, 0.0, 0.0, 0.0, 0.0, False, False, "unknown", ["No samples"])
            )
            continue

        rms = float(np.sqrt(np.mean(np.square(ch))))
        ptp = float(np.max(ch) - np.min(ch))
        std = float(np.std(ch))

        # Clipping
        clipping_fraction = 0.0
        is_clipped = False
        if clipping_abs_limit_uv is not None and clipping_abs_limit_uv > 0:
            limit = float(clipping_abs_limit_uv)
            clipped = np.abs(ch) >= limit
            clipping_fraction = float(np.mean(clipped))
            is_clipped = clipping_fraction > 0.01
            if is_clipped:
                notes.append(f"Possible clipping: {clipping_fraction*100:.1f}% samples at/above ±{limit:g} uV")
        else:
            notes.append("Clipping check skipped (no clipping bounds configured)")

        # Flatline: proportion of windows with near-zero std
        w = max(5, int(flatline_window_samples))
        flat_windows = 0
        total_windows = 0
        for start in range(0, n - w + 1, w):
            seg = ch[start:start + w]
            total_windows += 1
            if float(np.std(seg)) <= float(flatline_std_threshold):
                flat_windows += 1
        flatline_fraction = (flat_windows / total_windows) if total_windows > 0 else (1.0 if std <= flatline_std_threshold else 0.0)
        is_flatline = flatline_fraction > 0.5 or std <= flatline_std_threshold
        if is_flatline:
            notes.append(f"Possible flatline: std={std:.4g}, flatline_window_fraction={flatline_fraction:.2f}")

        if not np.all(np.isfinite(ch)):
            notes.append("Non-finite values present")
            quality = "bad"
        elif is_flatline and n > w:
            quality = "bad"
        elif is_clipped:
            quality = "warn"
        elif std < 0.1:
            notes.append("Very low amplitude; may be flat or disconnected (heuristic)")
            quality = "warn"
        else:
            quality = "ok"
            notes.append("No obvious clipping/flatline detected by heuristic checks")

        results.append(
            ChannelQuality(
                channel_index=i,
                name=names[i],
                n_samples=n,
                rms=rms,
                peak_to_peak=ptp,
                clipping_fraction=clipping_fraction,
                flatline_fraction=flatline_fraction,
                is_flatline=is_flatline,
                is_clipped=is_clipped,
                quality=quality,
                notes=notes,
            )
        )

    overall = "ok"
    if any(r.quality == "bad" for r in results):
        overall = "bad"
    elif any(r.quality == "warn" for r in results):
        overall = "warn"
    elif any(r.quality == "unknown" for r in results):
        overall = "unknown"

    return {
        "overall": overall,
        "n_channels": n_ch,
        "n_samples": n,
        "channels": [r.to_dict() for r in results],
        "disclaimer": (
            "Heuristic quality indicators only. They do not detect all artifacts "
            "(e.g. movement, EMG contamination, electrode pop, poor contact). "
            "Clipping bounds must be configured per device."
        ),
    }
