from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import numpy as np


@dataclass
class Prediction:
    trial_id: str
    predicted_label: str
    confidence: float
    model_name: str
    model_version: str
    probabilities: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "predicted_label": self.predicted_label,
            "confidence": self.confidence,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "probabilities": self.probabilities,
            "metadata": self.metadata,
        }


def _sorted_distribution_features(arr: np.ndarray, n_quantiles: int = 10, n_bins: int = 10) -> np.ndarray:
    """Permutation-invariant summary of a per-neuron vector.

    Destroys neuron identity by using sorted quantiles/histogram/moments.
    Used for Phase 11 population-level / permutation-invariant decoding.
    """
    x = np.asarray(arr, dtype=np.float32).ravel()
    if x.size == 0:
        return np.zeros((5 + n_quantiles + n_bins,), dtype=np.float32)
    feats = [float(np.mean(x)), float(np.std(x)), float(np.min(x)), float(np.max(x)), float(np.median(x))]
    qs = np.linspace(0.0, 1.0, n_quantiles)
    feats.extend([float(v) for v in np.quantile(x, qs)])
    hi = float(np.max(x))
    hist, _ = np.histogram(x, bins=n_bins, range=(0.0, max(hi, 1.0)))
    hist = hist.astype(np.float32)
    total = float(hist.sum())
    if total > 0:
        hist = hist / total
    feats.extend([float(v) for v in hist])
    return np.asarray(feats, dtype=np.float32)


def extract_observation_features(
    obs: Dict[str, Any],
    feature_mode: str = "combined",
    feature_set: str = "neuron_index",
) -> np.ndarray:
    """Extract a fixed-length numeric feature vector from an observation.

    The decoder uses ONLY this observation-derived vector. No simulator internals.

    feature_set:
      - neuron_index (default): preserves per-neuron ordering. Vulnerable to fixed
        encoder index signatures (Phase 10 shortcut) but is the legacy baseline.
        Default path is backward-compatible with Phase 10.
      - population_invariant: permutation-invariant summaries only (quantiles,
        histograms, moments, aggregate temporal summaries). No per-neuron identity.
      - combined: concatenates neuron_index and population_invariant features.
    """
    if feature_set not in {"neuron_index", "population_invariant", "combined"}:
        raise ValueError(f"unknown feature_set: {feature_set}")
    mode = feature_mode
    fs = feature_set

    def _popinv_block() -> List[float]:
        out: List[float] = []
        # rates distribution
        rates = None
        counts = None
        if "mean_firing_rate_hz" in obs:
            rates = np.asarray(obs["mean_firing_rate_hz"], dtype=np.float32).ravel()
        if "spike_counts" in obs:
            counts = np.asarray(obs["spike_counts"], dtype=np.float32).ravel()
        if rates is None and counts is not None:
            dur_s = max(float(obs.get("duration_ms", 1000.0)) / 1000.0, 1e-9)
            rates = counts / dur_s
        if rates is None:
            rates = np.zeros((0,), dtype=np.float32)
        out.extend(_sorted_distribution_features(rates).tolist())
        # total spikes / sparsity
        if counts is not None:
            out.append(float(np.sum(counts)))
            out.append(float(np.mean(counts > 0)) if len(counts) else 0.0)
        else:
            out.extend([0.0, 0.0])
        # exc/inh
        if "excitatory_inhibitory_rate_hz" in obs:
            out.extend(np.asarray(obs["excitatory_inhibitory_rate_hz"], dtype=np.float32).ravel().tolist())
        else:
            out.extend([0.0, 0.0])
        # population temporal summary
        if "population_rate_hz" in obs:
            pr = np.asarray(obs["population_rate_hz"], dtype=np.float32).ravel()
            if len(pr):
                out.extend([float(np.mean(pr)), float(np.std(pr)), float(np.max(pr)), float(np.min(pr))])
                bins = np.array_split(pr, min(10, len(pr)))
                out.extend([float(np.mean(b)) for b in bins])
            else:
                out.extend([0.0] * 14)
        else:
            out.extend([0.0] * 14)
        # lfp summary
        if "lfp_proxy_mv" in obs:
            lfp = np.asarray(obs["lfp_proxy_mv"], dtype=np.float32).ravel()
            if len(lfp):
                out.extend([float(np.mean(lfp)), float(np.std(lfp)), float(np.min(lfp)), float(np.max(lfp))])
                bins = np.array_split(lfp, min(10, len(lfp)))
                out.extend([float(np.mean(b)) for b in bins])
            else:
                out.extend([0.0] * 14)
        else:
            out.extend([0.0] * 14)
        # membrane summary (if present) - permutation invariant
        if "membrane_mv" in obs:
            out.extend(_sorted_distribution_features(np.asarray(obs["membrane_mv"], dtype=np.float32).ravel()).tolist())
        return out

    def _neuron_index_block() -> List[float]:
        # BACKWARD-COMPATIBLE default path (Phase 10).
        feats: List[float] = []
        # per-neuron mean firing rates (most common neural decoding feature)
        if mode in ("combined", "spike_counts_rates", "spike_timing"):
            if "mean_firing_rate_hz" in obs:
                rates = np.asarray(obs["mean_firing_rate_hz"], dtype=np.float32).ravel()
                feats.extend(rates.tolist())
                feats.append(float(np.mean(rates)))
                feats.append(float(np.std(rates)))
                feats.append(float(np.max(rates)))
            else:
                # fallback: derive from spike counts
                counts = np.asarray(obs.get("spike_counts", []), dtype=np.float32).ravel()
                dur_s = max(float(obs.get("duration_ms", 1000)) / 1000.0, 1e-9)
                rates = counts / dur_s
                feats.extend(rates.tolist())
                if len(rates):
                    feats.extend([float(np.mean(rates)), float(np.std(rates)), float(np.max(rates))])
                else:
                    feats.extend([0.0, 0.0, 0.0])

        # exc/inh rates
        if mode in ("combined", "population", "spike_counts_rates", "spike_timing"):
            if "excitatory_inhibitory_rate_hz" in obs:
                ei = np.asarray(obs["excitatory_inhibitory_rate_hz"], dtype=np.float32).ravel()
                feats.extend(ei.tolist())
            else:
                feats.extend([0.0, 0.0])

        # population rate summary
        if mode in ("combined", "population"):
            if "population_rate_hz" in obs:
                pr = np.asarray(obs["population_rate_hz"], dtype=np.float32).ravel()
                if len(pr):
                    feats.extend([float(np.mean(pr)), float(np.std(pr)), float(np.max(pr)), float(np.min(pr))])
                    bins = np.array_split(pr, min(10, len(pr)))
                    feats.extend([float(np.mean(b)) for b in bins])
                else:
                    feats.extend([0.0] * 14)
            else:
                feats.extend([0.0] * 14)

        # LFP proxy summary
        if mode in ("combined", "waveform_proxy"):
            if "lfp_proxy_mv" in obs:
                lfp = np.asarray(obs["lfp_proxy_mv"], dtype=np.float32).ravel()
                if len(lfp):
                    feats.extend([float(np.mean(lfp)), float(np.std(lfp)), float(np.min(lfp)), float(np.max(lfp))])
                    bins = np.array_split(lfp, min(10, len(lfp)))
                    feats.extend([float(np.mean(b)) for b in bins])
                else:
                    feats.extend([0.0] * 14)
            else:
                feats.extend([0.0] * 14)

        # membrane
        if mode in ("combined", "membrane_voltage"):
            if "membrane_mv" in obs:
                mem = np.asarray(obs["membrane_mv"], dtype=np.float32).ravel()
                feats.extend(mem.tolist())

        # spike count total / sparsity
        if "spike_counts" in obs:
            counts = np.asarray(obs["spike_counts"], dtype=np.float32).ravel()
            feats.append(float(np.sum(counts)))
            feats.append(float(np.mean(counts > 0)) if len(counts) else 0.0)
        else:
            feats.extend([0.0, 0.0])
        return feats

    if fs == "neuron_index":
        feats = _neuron_index_block()
    elif fs == "population_invariant":
        feats = _popinv_block()
    else:  # combined
        feats = _neuron_index_block() + _popinv_block()

    if not feats:
        # fallback for unexpected obs shape
        for k, v in obs.items():
            if k in {"trial_id", "modality", "version", "provenance", "duration_ms", "dt_ms", "sample_rate_hz", "n_neurons"}:
                continue
            if isinstance(v, (list, tuple, np.ndarray)):
                arr = np.asarray(v)
                if arr.dtype == object:
                    continue
                if np.issubdtype(arr.dtype, np.number):
                    if fs == "population_invariant":
                        feats.extend(_sorted_distribution_features(arr.astype(np.float32).ravel()).tolist())
                    else:
                        feats.extend(arr.astype(np.float32).ravel().tolist())
    if not feats:
        return np.zeros((1,), dtype=np.float32)
    return np.asarray(feats, dtype=np.float32)


def align_feature_vector(x: np.ndarray, dim: int) -> np.ndarray:
    """Pad/truncate a feature vector to a fixed dimension.

    This is a defensive compatibility measure for cross-config evaluations where
    observation dimensionality may differ. It does NOT leak simulator internals.
    """
    x = np.asarray(x, dtype=np.float32).ravel()
    if x.shape[0] == dim:
        return x
    if x.shape[0] > dim:
        return x[:dim]
    out = np.zeros((dim,), dtype=np.float32)
    out[: x.shape[0]] = x
    return out


def _resample_1d(x: np.ndarray, length: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).ravel()
    if length <= 0:
        return np.zeros((0,), dtype=np.float32)
    if len(x) == 0:
        return np.zeros((length,), dtype=np.float32)
    if len(x) == length:
        return x.astype(np.float32)
    idx = np.linspace(0, len(x) - 1, num=length)
    lo = np.floor(idx).astype(int)
    hi = np.clip(lo + 1, 0, len(x) - 1)
    w = idx - lo
    return ((1 - w) * x[lo] + w * x[hi]).astype(np.float32)


def extract_observation_sequence(
    obs: Dict[str, Any],
    max_steps: int = 128,
    feature_mode: str = "combined",
    feature_set: str = "neuron_index",
) -> np.ndarray:
    """Extract a temporal feature sequence (T, C) from an observation.

    Uses ONLY observation fields exposed by the gateway. Feature modes support
    ablation experiments:
      - spike_timing: binned spike-count sequence (population + exc/inh proxy)
      - spike_counts_rates: per-trial static rate/count features broadcast as sequence
      - membrane_voltage: membrane-derived temporal sequence (if available)
      - waveform_proxy: LFP/proxy waveform sequence
      - population: population-rate/aggregate sequence
      - combined: all available temporal channels

    feature_set:
      - neuron_index (default): may include per-neuron rate/count vectors.
      - population_invariant: excludes per-neuron identity; uses aggregate/distributional
        summaries and population temporal channels only.
      - combined: includes both.
    """
    mode = feature_mode
    fs = feature_set
    if fs not in {"neuron_index", "population_invariant", "combined"}:
        raise ValueError(f"unknown feature_set: {fs}")
    channels: List[np.ndarray] = []

    def add_channel(arr: Any) -> None:
        channels.append(_resample_1d(np.asarray(arr, dtype=np.float32), max_steps))

    def add_static_vector(values: List[float]) -> None:
        # broadcast static features across time as a simple baseline-compatible sequence
        v = np.asarray(values, dtype=np.float32).ravel()
        if len(v) == 0:
            return
        mat = np.tile(v[None, :], (max_steps, 1))
        for i in range(mat.shape[1]):
            channels.append(mat[:, i].astype(np.float32))

    has_pop = "population_rate_hz" in obs
    has_lfp = "lfp_proxy_mv" in obs
    has_mem = "membrane_mv" in obs
    has_spikes = "spike_counts" in obs or "mean_firing_rate_hz" in obs
    has_spike_times = "spike_times_ms" in obs

    if mode == "spike_timing":
        # build binned spike activity over time from spike times
        duration = float(obs.get("duration_ms", 1.0))
        T = max_steps
        edges = np.linspace(0.0, duration, num=T + 1)
        pop = np.zeros(T, dtype=np.float32)
        exc = np.zeros(T, dtype=np.float32)
        inh = np.zeros(T, dtype=np.float32)
        types = np.asarray(obs.get("neuron_types", []), dtype=np.int32).ravel()
        spike_times = obs.get("spike_times_ms", [])
        if isinstance(spike_times, list):
            for i, times in enumerate(spike_times):
                t = np.asarray(times, dtype=np.float32).ravel()
                if len(t) == 0:
                    continue
                counts, _ = np.histogram(t, bins=edges)
                c = counts.astype(np.float32)
                pop += c
                if i < len(types):
                    if types[i] == 0:
                        exc += c
                    else:
                        inh += c
                else:
                    exc += c
        # normalize by neuron count where possible
        n = max(1, int(obs.get("n_neurons", len(spike_times) if isinstance(spike_times, list) else 1)))
        add_channel(pop / n)
        add_channel(exc / max(1, int(np.sum(types == 0)) if len(types) else n))
        add_channel(inh / max(1, int(np.sum(types == 1)) if len(types) else 1))
        # also include timing dispersion proxy
        if has_pop:
            add_channel(obs["population_rate_hz"])
        if len(channels) == 0:
            add_channel(np.zeros(max_steps, dtype=np.float32))

    elif mode == "spike_counts_rates":
        rates = np.asarray(obs.get("mean_firing_rate_hz", obs.get("spike_counts", [])), dtype=np.float32).ravel()
        counts = np.asarray(obs.get("spike_counts", []), dtype=np.float32).ravel()
        static = []
        if len(rates):
            static.extend([float(np.mean(rates)), float(np.std(rates)), float(np.max(rates))])
        if len(counts):
            static.extend([float(np.sum(counts)), float(np.mean(counts > 0))])
        ei = np.asarray(obs.get("excitatory_inhibitory_rate_hz", []), dtype=np.float32).ravel()
        static.extend([float(x) for x in ei[:2]])
        add_static_vector(static or [0.0])
        # keep a minimal temporal anchor so RNN still runs
        if has_pop:
            add_channel(np.full(max_steps, float(np.mean(np.asarray(obs["population_rate_hz"], dtype=np.float32))), dtype=np.float32))

    elif mode == "membrane_voltage":
        if has_mem:
            mem = np.asarray(obs["membrane_mv"], dtype=np.float32)
            if mem.ndim == 2 and mem.shape[1] > 0:
                # aggregate membrane channels: mean, std, min, max over neurons
                add_channel(np.mean(mem, axis=0))
                add_channel(np.std(mem, axis=0))
                add_channel(np.min(mem, axis=0))
                add_channel(np.max(mem, axis=0))
            else:
                add_channel(np.zeros(max_steps, dtype=np.float32))
        else:
            # modality does not expose membrane voltage
            add_channel(np.zeros(max_steps, dtype=np.float32))
        if has_pop:
            add_channel(obs["population_rate_hz"])

    elif mode == "waveform_proxy":
        if has_lfp:
            add_channel(obs["lfp_proxy_mv"])
        if has_pop:
            add_channel(obs["population_rate_hz"])
        if not channels:
            add_channel(np.zeros(max_steps, dtype=np.float32))

    elif mode == "population":
        if has_pop:
            add_channel(obs["population_rate_hz"])
        if has_lfp:
            add_channel(obs["lfp_proxy_mv"])
        ei = np.asarray(obs.get("excitatory_inhibitory_rate_hz", []), dtype=np.float32).ravel()
        if len(ei):
            add_static_vector([float(x) for x in ei[:2]])
        if not channels:
            add_channel(np.zeros(max_steps, dtype=np.float32))

    else:  # combined
        if has_pop:
            add_channel(obs["population_rate_hz"])
        if has_lfp:
            add_channel(obs["lfp_proxy_mv"])
        if has_mem:
            mem = np.asarray(obs["membrane_mv"], dtype=np.float32)
            if mem.ndim == 2 and mem.shape[1] > 0:
                add_channel(np.mean(mem, axis=0))
                add_channel(np.std(mem, axis=0))
        if has_spike_times:
            # lightweight binned population + exc/inh spike activity
            duration = float(obs.get("duration_ms", 1.0))
            edges = np.linspace(0.0, duration, num=max_steps + 1)
            pop = np.zeros(max_steps, dtype=np.float32)
            exc = np.zeros(max_steps, dtype=np.float32)
            inh = np.zeros(max_steps, dtype=np.float32)
            spike_times = obs.get("spike_times_ms", [])
            types = np.asarray(obs.get("neuron_types", []), dtype=np.int32).ravel()
            if isinstance(spike_times, list):
                for i, times in enumerate(spike_times):
                    t = np.asarray(times, dtype=np.float32).ravel()
                    if len(t) == 0:
                        continue
                    c = np.histogram(t, bins=edges)[0].astype(np.float32)
                    pop += c
                    if i < len(types):
                        (exc if types[i] == 0 else inh).__iadd__(c)
                    else:
                        exc += c
            n = max(1, int(obs.get("n_neurons", 1)))
            n_exc = max(1, int(np.sum(types == 0)) if len(types) else n)
            n_inh = max(1, int(np.sum(types == 1)) if len(types) else 1)
            add_channel(pop / n)
            add_channel(exc / n_exc)
            add_channel(inh / n_inh)
        elif has_spikes:
            rates = np.asarray(obs.get("mean_firing_rate_hz", []), dtype=np.float32).ravel()
            if len(rates):
                add_static_vector([float(np.mean(rates)), float(np.std(rates)), float(np.max(rates))])
        if not channels:
            add_channel(np.zeros(max_steps, dtype=np.float32))

    X = np.stack(channels, axis=1).astype(np.float32)
    # replace NaN/inf
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X
