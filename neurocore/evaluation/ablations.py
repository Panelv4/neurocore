from __future__ import annotations

from typing import Any, Dict, List, Optional
import copy
import time

import numpy as np

from neurocore.simulator.engine import NetworkConfig
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder, TemporalConvDecoder
from .runner import generate_dataset, _make_held_out_config, evaluate_decoder


ABLATION_MODES = [
    "spike_timing",
    "spike_counts_rates",
    "membrane_voltage",
    "waveform_proxy",
    "population",
    "combined",
]

# Which observation keys are kept per ablation. Keys not listed here but needed
# for structure (trial_id, modality, dt_ms, duration_ms, n_neurons, neuron_types,
# time_ms, measurement_profile) are always kept.
ABLATION_KEEP: Dict[str, set] = {
    "spike_timing": {"spike_times_ms", "spike_train_binary", "spike_counts", "mean_firing_rate_hz", "inter_spike_intervals_ms"},
    "spike_counts_rates": {"spike_counts", "mean_firing_rate_hz", "excitatory_inhibitory_rate_hz"},
    "membrane_voltage": {"membrane_mv"},
    "waveform_proxy": {"lfp_proxy_mv"},
    "population": {"population_rate_hz", "excitatory_inhibitory_rate_hz", "lfp_proxy_mv"},
    "combined": {
        "spike_times_ms", "spike_counts", "mean_firing_rate_hz", "inter_spike_intervals_ms",
        "population_rate_hz", "membrane_mv", "lfp_proxy_mv", "spike_train_binary",
        "excitatory_inhibitory_rate_hz", "synaptic_input_nA",
    },
}

STRUCTURAL_KEYS = {
    "trial_id", "modality", "dt_ms", "duration_ms", "n_neurons", "neuron_types", "time_ms", "measurement_profile",
}


def filter_observation_for_ablation(obs: Dict[str, Any], ablation: str) -> Dict[str, Any]:
    if ablation not in ABLATION_KEEP:
        raise ValueError(f"Unknown ablation: {ablation}")
    keep = set(STRUCTURAL_KEYS) | set(ABLATION_KEEP[ablation])
    return {k: copy.deepcopy(v) for k, v in obs.items() if k in keep}


def filter_observations(observations: List[Dict[str, Any]], ablation: str) -> List[Dict[str, Any]]:
    return [filter_observation_for_ablation(o, ablation) for o in observations]


def run_ablation_study(
    config: NetworkConfig,
    stimuli: List[str],
    modality: str = "extracellular_sim",
    repeats_train: int = 6,
    repeats_test: int = 3,
    seed: int = 42,
    evaluation_mode: str = "within_config",
    held_out_config: Optional[NetworkConfig] = None,
    n_boot: int = 300,
) -> Dict[str, Any]:
    """Compare decoder performance across measurement ablations."""
    if evaluation_mode not in ("within_config", "held_out_config"):
        raise ValueError("evaluation_mode must be within_config or held_out_config")

    t0 = time.time()
    train_ds = generate_dataset(config, stimuli, repeats=repeats_train, modality=modality, seed=seed)
    if evaluation_mode == "held_out_config":
        test_cfg = held_out_config or _make_held_out_config(config, seed=seed + 99991)
        test_ds = generate_dataset(test_cfg, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)
    else:
        test_cfg = config
        test_ds = generate_dataset(config, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)

    ablation_results: Dict[str, Any] = {}
    for ablation in ABLATION_MODES:
        tr_obs = filter_observations(train_ds["observations"], ablation)
        te_obs = filter_observations(test_ds["observations"], ablation)

        # Skip ablations that have no meaningful data for this modality
        sample = te_obs[0] if te_obs else {}
        available = [k for k in sample.keys() if k not in STRUCTURAL_KEYS]
        if not available:
            ablation_results[ablation] = {"status": "skipped", "reason": "no measurement fields available for this modality/ablation"}
            continue

        # Baselines + softmax + temporal conv
        res: Dict[str, Any] = {"available_measurement_fields": available}
        for name, make in [
            ("majority", lambda: MajorityDecoder(labels=stimuli)),
            ("rate_centroid", lambda: RateCentroidDecoder()),
            ("softmax_supervised", lambda: SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed)),
        ]:
            dec = make()
            dec.fit(tr_obs, train_ds["labels"])
            res[name] = evaluate_decoder(dec, te_obs, test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
            res[name].pop("predictions", None)

        # Temporal conv uses feature_mode aligned to ablation
        feature_mode = ablation
        tcn = TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=250, l2=0.001, seed=seed, max_steps=64, feature_mode=feature_mode)
        tcn.fit(tr_obs, train_ds["labels"])
        res["temporal_conv"] = evaluate_decoder(tcn, te_obs, test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
        res["temporal_conv"].pop("predictions", None)
        res["temporal_conv"]["feature_mode"] = feature_mode
        ablation_results[ablation] = res

    return {
        "status": "ok",
        "evaluation_mode": evaluation_mode,
        "modality": modality,
        "stimuli": stimuli,
        "n_train": len(train_ds["labels"]),
        "n_test": len(test_ds["labels"]),
        "seed": seed,
        "config": config.to_dict(),
        "test_config": test_cfg.to_dict(),
        "ablation_results": ablation_results,
        "elapsed_seconds": time.time() - t0,
        "notes": [
            "Ablation removes measurement fields from observations before decoder training/evaluation.",
            "Not all ablations are meaningful for every modality (e.g. membrane_voltage absent in extracellular_sim).",
            "Synthetic only; ablation results do not imply real-neural decoding capability.",
        ],
    }


def run_negative_control_shuffle(
    config: NetworkConfig,
    stimuli: List[str],
    modality: str = "extracellular_sim",
    repeats_train: int = 6,
    repeats_test: int = 3,
    seed: int = 42,
    evaluation_mode: str = "within_config",
    n_boot: int = 300,
) -> Dict[str, Any]:
    """Train on shuffled labels; performance should be near chance."""
    train_ds = generate_dataset(config, stimuli, repeats=repeats_train, modality=modality, seed=seed)
    if evaluation_mode == "held_out_config":
        test_cfg = _make_held_out_config(config, seed=seed + 99991)
        test_ds = generate_dataset(test_cfg, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)
    else:
        test_cfg = config
        test_ds = generate_dataset(config, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)

    rng = np.random.default_rng(seed + 12345)
    shuffled = list(train_ds["labels"])
    rng.shuffle(shuffled)

    results = {}
    # softmax
    sm = SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed)
    sm.fit(train_ds["observations"], shuffled)
    results["softmax_shuffled_labels"] = evaluate_decoder(sm, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
    results["softmax_shuffled_labels"].pop("predictions", None)
    # temporal
    tcn = TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=250, l2=0.001, seed=seed, max_steps=64, feature_mode="combined")
    tcn.fit(train_ds["observations"], shuffled)
    results["temporal_conv_shuffled_labels"] = evaluate_decoder(tcn, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
    results["temporal_conv_shuffled_labels"].pop("predictions", None)

    # chance reference
    results["chance_reference"] = {"accuracy": 1.0 / max(1, len(stimuli)), "n_classes": len(stimuli)}

    return {
        "status": "ok",
        "control": "shuffled_training_labels",
        "evaluation_mode": evaluation_mode,
        "modality": modality,
        "stimuli": stimuli,
        "n_train": len(train_ds["labels"]),
        "n_test": len(test_ds["labels"]),
        "seed": seed,
        "results": results,
        "notes": [
            "Negative control: training labels were shuffled randomly before fitting.",
            "Near-chance performance is expected; substantially above-chance performance would indicate leakage or a bug.",
            "This is a control, not proof of absence of all leakage.",
        ],
    }


def run_robustness_sweep(
    config: NetworkConfig,
    stimuli: List[str],
    modality: str = "extracellular_sim",
    repeats_train: int = 6,
    repeats_test: int = 3,
    seeds: Optional[List[int]] = None,
    noise_levels: Optional[List[float]] = None,
    held_out: bool = True,
    n_boot: int = 200,
) -> Dict[str, Any]:
    """Evaluate robustness across seeds, noise levels, and held-out configs."""
    seeds = seeds or [1, 2, 3]
    noise_levels = noise_levels or [0.5, 0.8, 1.2]
    rows = []
    t0 = time.time()
    for noise in noise_levels:
        for seed in seeds:
            cfg = NetworkConfig(
                n_excitatory=config.n_excitatory,
                n_inhibitory=config.n_inhibitory,
                dt_ms=config.dt_ms,
                duration_ms=config.duration_ms,
                seed=seed,
                model=config.model,
                synapse=config.synapse,
                lif=config.lif,
                alif=config.alif,
                stimulus=config.stimulus,
                noise_std_mv=float(noise),
            )
            for eval_mode in (["within_config", "held_out_config"] if held_out else ["within_config"]):
                train_ds = generate_dataset(cfg, stimuli, repeats=repeats_train, modality=modality, seed=seed)
                if eval_mode == "held_out_config":
                    test_cfg = _make_held_out_config(cfg, seed=seed + 99991)
                    test_ds = generate_dataset(test_cfg, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)
                else:
                    test_cfg = cfg
                    test_ds = generate_dataset(cfg, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)

                # compact evaluation: softmax + temporal + random
                row: Dict[str, Any] = {
                    "seed": seed,
                    "noise_std_mv": float(noise),
                    "evaluation_mode": eval_mode,
                    "n_train": len(train_ds["labels"]),
                    "n_test": len(test_ds["labels"]),
                }
                rd = RandomDecoder(labels=stimuli, seed=seed); rd.fit(train_ds["observations"], train_ds["labels"])
                row["random_accuracy"] = evaluate_decoder(rd, test_ds["observations"], test_ds["labels"], stimuli, with_ci=False)["accuracy"]
                sm = SoftmaxDecoder(lr=0.05, epochs=300, l2=0.01, seed=seed); sm.fit(train_ds["observations"], train_ds["labels"])
                sm_res = evaluate_decoder(sm, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
                row["softmax_accuracy"] = sm_res["accuracy"]
                row["softmax_ci95"] = sm_res["confidence_intervals"]["accuracy"]
                tcn = TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=200, l2=0.001, seed=seed, max_steps=64, feature_mode="combined")
                tcn.fit(train_ds["observations"], train_ds["labels"])
                tcn_res = evaluate_decoder(tcn, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
                row["temporal_conv_accuracy"] = tcn_res["accuracy"]
                row["temporal_conv_ci95"] = tcn_res["confidence_intervals"]["accuracy"]
                rows.append(row)

    # aggregate
    summary = {}
    for eval_mode in ["within_config", "held_out_config"]:
        subset = [r for r in rows if r["evaluation_mode"] == eval_mode]
        if not subset:
            continue
        summary[eval_mode] = {}
        for key in ["softmax_accuracy", "temporal_conv_accuracy", "random_accuracy"]:
            vals = [float(r[key]) for r in subset]
            summary[eval_mode][key] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "n_runs": len(vals),
            }
    return {
        "status": "ok",
        "modality": modality,
        "stimuli": stimuli,
        "seeds": seeds,
        "noise_levels": noise_levels,
        "held_out_included": held_out,
        "rows": rows,
        "summary": summary,
        "elapsed_seconds": time.time() - t0,
        "notes": [
            "Robustness sweep is synthetic and small-scale; not a claim of real-world robustness.",
            "Held-out config uses different realization parameters (same network size) per seed.",
            "CI per row is bootstrap over test trials; summary std is across runs.",
        ],
    }
