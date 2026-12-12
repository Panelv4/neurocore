from __future__ import annotations

from typing import Any, Dict, List, Optional
import hashlib
import time
import uuid

import numpy as np

from neurocore.simulator.engine import Simulator, NetworkConfig
from neurocore.observation_gateway.gateway import export_observation
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder, TemporalConvDecoder, TemporalRNNDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from .metrics import classification_metrics, classification_metrics_with_ci


def generate_dataset(
    config: NetworkConfig,
    stimuli: List[str],
    repeats: int,
    modality: str,
    seed: int = 0,
) -> Dict[str, List[Any]]:
    sim = Simulator(config)
    rng = np.random.default_rng(seed)
    observations = []
    labels = []
    trial_ids = []
    records = []
    for rep in range(repeats):
        block = list(stimuli)
        rng.shuffle(block)
        for i, stim in enumerate(block):
            # Opaque trial ID (no stimulus label leakage in ID)
            opaque = hashlib.sha256(f"{seed}|{rep}|{i}|{stim}".encode("utf-8")).hexdigest()[:10]
            trial_id = f"ds_{opaque}"
            trial_seed = seed + rep * 1000 + i
            trial = sim.run_trial(stimulus=stim, trial_id=trial_id, trial_seed=trial_seed)
            obs = export_observation(trial, modality=modality)
            obs["trial_id"] = trial_id
            observations.append(obs)
            labels.append(stim)
            trial_ids.append(trial_id)
            records.append({
                "trial_id": trial_id,
                "stimulus_label": stim,
                "trial_seed": trial_seed,
                "config_seed": config.seed,
                "n_spikes_total": int(obs.get("n_spikes_total", 0)),
                "mean_rate_hz": float(obs.get("mean_rate_hz", 0.0)),
            })
    return {"observations": observations, "labels": labels, "trial_ids": trial_ids, "records": records}


def split_dataset(dataset: Dict[str, List[Any]], test_ratio: float = 0.25, seed: int = 0):
    """Split a dataset by stratified random sampling.

    WARNING: This is a within-dataset split. It MUST NOT be presented as
    cross-config generalisation evidence. Use held_out_config evaluation for that.
    """
    obs = dataset["observations"]
    labels = dataset["labels"]
    rng = np.random.default_rng(seed)
    idx_by_label: Dict[str, List[int]] = {}
    for i, y in enumerate(labels):
        idx_by_label.setdefault(y, []).append(i)
    train_idx, test_idx = [], []
    for y, idxs in idx_by_label.items():
        arr = np.array(idxs)
        rng.shuffle(arr)
        n_test = max(1, int(round(len(arr) * test_ratio)))
        n_test = min(n_test, len(arr) - 1) if len(arr) > 1 else 0
        test_idx.extend(arr[:n_test].tolist())
        train_idx.extend(arr[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    def subset(idxs):
        return {"observations": [obs[i] for i in idxs], "labels": [labels[i] for i in idxs]}
    return subset(train_idx), subset(test_idx), train_idx, test_idx


def _make_held_out_config(base: NetworkConfig, seed: int) -> NetworkConfig:
    """Create a held-out config: same task but different network realization/conditions.

    This is used for cross-config generalisation evaluation. It changes simulator
    realization parameters (seed/connectivity/weights/noise/stimulus gain) while
    keeping the task and model family the same. The decoder is NOT told about these changes.

    Neuron counts are kept equal to preserve observation dimensionality for the
    current feature-vector decoders; generalisation is across realization/config
    parameters, not across different vector shapes.
    """
    rng = np.random.default_rng(seed)
    noise = float(max(0.1, base.noise_std_mv + float(rng.uniform(-0.35, 0.35))))
    # perturb synapse/stimulus parameters deterministically
    syn = type(base.synapse)(
        weight_exc_nA=float(max(0.5, base.synapse.weight_exc_nA * float(rng.uniform(0.8, 1.25)))),
        weight_inh_nA=float(min(-0.5, base.synapse.weight_inh_nA * float(rng.uniform(0.8, 1.25)))),
        p_exc=float(min(0.5, max(0.05, base.synapse.p_exc * float(rng.uniform(0.8, 1.2))))),
        p_inh=float(min(0.5, max(0.03, base.synapse.p_inh * float(rng.uniform(0.8, 1.2))))),
        delay_min_ms=base.synapse.delay_min_ms,
        delay_max_ms=base.synapse.delay_max_ms,
        weight_jitter=base.synapse.weight_jitter,
    )
    stim = type(base.stimulus)(
        input_neurons=base.stimulus.input_neurons,
        pulse_current_nA=float(max(5.0, base.stimulus.pulse_current_nA * float(rng.uniform(0.85, 1.2)))),
        pulse_width_ms=base.stimulus.pulse_width_ms,
        pulse_jitter_ms=base.stimulus.pulse_jitter_ms,
        background_rate_hz=float(max(0.5, base.stimulus.background_rate_hz * float(rng.uniform(0.7, 1.4)))),
        background_weight_mv=float(max(0.2, base.stimulus.background_weight_mv * float(rng.uniform(0.7, 1.4)))),
    )
    return NetworkConfig(
        n_excitatory=base.n_excitatory,
        n_inhibitory=base.n_inhibitory,
        dt_ms=base.dt_ms,
        duration_ms=base.duration_ms,
        seed=seed,
        model=base.model,
        synapse=syn,
        lif=base.lif,
        alif=base.alif,
        stimulus=stim,
        noise_std_mv=noise,
    )



def _compact_replay_snapshot(obs: Dict[str, Any], label: str, split: str, prediction: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Compact replay snapshot for UI. Contains observation-derived signals and controller label (report-only)."""
    def downsample(arr, max_n=160):
        a = np.asarray(arr)
        if a.ndim != 1:
            return a.tolist()
        if len(a) <= max_n:
            return [float(x) for x in a]
        idx = np.linspace(0, len(a)-1, num=max_n).astype(int)
        return [float(a[i]) for i in idx]

    snap = {
        "trial_id": obs.get("trial_id"),
        "split": split,
        "controller_label": label,
        "modality": obs.get("modality"),
        "duration_ms": obs.get("duration_ms"),
        "n_neurons": obs.get("n_neurons"),
        "mean_firing_rate_hz": downsample(obs.get("mean_firing_rate_hz", []), 120),
        "spike_counts": downsample(obs.get("spike_counts", []), 120),
        "population_rate_hz": downsample(obs.get("population_rate_hz", []), 160),
        "lfp_proxy_mv": downsample(obs.get("lfp_proxy_mv", []), 160),
        "excitatory_inhibitory_rate_hz": [float(x) for x in np.asarray(obs.get("excitatory_inhibitory_rate_hz", []), dtype=np.float32).ravel()[:2]],
    }
    # small raster sample
    spike_times = obs.get("spike_times_ms", [])
    if isinstance(spike_times, list):
        raster = []
        for i, times in enumerate(spike_times[:40]):
            t = np.asarray(times, dtype=np.float32).ravel()[:60]
            raster.append({"neuron": i, "times_ms": [float(x) for x in t]})
        snap["raster_sample"] = raster
    if prediction is not None:
        snap["prediction"] = prediction
    return snap

def evaluate_decoder(decoder, observations: List[Dict[str, Any]], labels: List[str], stimuli: List[str], *, with_ci: bool = True, n_boot: int = 500, seed: int = 0) -> Dict[str, Any]:
    preds = []
    confidences = []
    t0 = time.time()
    for obs in observations:
        p = decoder.predict(obs)
        preds.append(p.predicted_label)
        confidences.append(float(getattr(p, "confidence", 0.0)))
    dt = time.time() - t0
    if with_ci:
        metrics = classification_metrics_with_ci(labels, preds, stimuli, n_boot=n_boot, confidence=0.95, seed=seed)
    else:
        metrics = classification_metrics(labels, preds, stimuli)
    metrics["inference_seconds"] = dt
    metrics["predictions"] = preds
    metrics["mean_confidence"] = float(np.mean(confidences)) if confidences else None
    return metrics


def run_comparison_experiment(
    config: NetworkConfig,
    stimuli: List[str],
    modality: str = "extracellular_sim",
    repeats_train: int = 8,
    repeats_test: int = 4,
    seed: int = 42,
    reward_correct: float = 1.0,
    reward_incorrect: float = -1.0,
    evaluation_mode: str = "within_config",
    held_out_config: Optional[NetworkConfig] = None,
    include_temporal: bool = True,
    include_negative_control: bool = True,
    n_boot: int = 500,
) -> Dict[str, Any]:
    """Run end-to-end experiment: dataset generation, train baselines/softmax, run reward loop, evaluate.

    evaluation_mode:
      - "within_config": test trials use different trial seeds but SAME network config.
        Useful for within-distribution checks. NOT a cross-config generalisation claim.
      - "held_out_config": test trials come from a DIFFERENT network config/realization.
        Stronger generalisation check (the decoder never saw this config during training).
    """
    if evaluation_mode not in ("within_config", "held_out_config"):
        raise ValueError("evaluation_mode must be 'within_config' or 'held_out_config'")

    t0 = time.time()
    train_ds = generate_dataset(config, stimuli, repeats=repeats_train, modality=modality, seed=seed)

    if evaluation_mode == "held_out_config":
        test_cfg = held_out_config or _make_held_out_config(config, seed=seed + 99991)
        test_ds = generate_dataset(test_cfg, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)
    else:
        test_cfg = config
        test_ds = generate_dataset(config, stimuli, repeats=repeats_test, modality=modality, seed=seed + 10000)

    results: Dict[str, Any] = {}

    # Random
    random_dec = RandomDecoder(labels=stimuli, seed=seed)
    random_dec.fit(train_ds["observations"], train_ds["labels"])
    results["random"] = evaluate_decoder(random_dec, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)

    # Majority
    maj = MajorityDecoder(labels=stimuli)
    maj.fit(train_ds["observations"], train_ds["labels"])
    results["majority"] = evaluate_decoder(maj, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)

    # Rate centroid
    rc = RateCentroidDecoder()
    rc.fit(train_ds["observations"], train_ds["labels"])
    results["rate_centroid"] = evaluate_decoder(rc, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)

    # Supervised softmax
    sm = SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed)
    sm.fit(train_ds["observations"], train_ds["labels"])
    results["softmax_supervised"] = evaluate_decoder(sm, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
    results["softmax_supervised"]["train_loss_final"] = float(sm.loss_history[-1]) if sm.loss_history else None

    # Temporal decoder (TCN-lite)
    if include_temporal:
        tcn = TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=300, l2=0.001, seed=seed, max_steps=64, feature_mode="combined")
        tcn.fit(train_ds["observations"], train_ds["labels"])
        results["temporal_conv"] = evaluate_decoder(tcn, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
        results["temporal_conv"]["train_loss_final"] = float(tcn.loss_history[-1]) if tcn.loss_history else None
        results["temporal_conv"]["model_config"] = {"channels": 12, "kernel_size": 3, "epochs": 300, "max_steps": 64, "feature_mode": "combined"}

    # Reward-modulated online decoder (trained by feedback loop over training block)
    rm = RewardModulatedDecoder(labels=stimuli, lr=0.01, seed=seed)
    rm.observe_for_scaling(train_ds["observations"])
    # online training pass
    train_preds = []
    train_true = []
    reward_log = []
    for obs, label in zip(train_ds["observations"], train_ds["labels"]):
        pred = rm.predict(obs)
        train_preds.append(pred.predicted_label)
        train_true.append(label)
        reward = reward_correct if pred.predicted_label == label else reward_incorrect
        rm.apply_feedback(correct_label=label, reward=reward)
        reward_log.append({
            "predicted": pred.predicted_label,
            "correct_label": label,
            "reward": reward,
            "correct": pred.predicted_label == label,
        })
    results["reward_modulated"] = evaluate_decoder(rm, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
    results["reward_modulated"]["train_accuracy_online"] = float(np.mean([a == b for a, b in zip(train_preds, train_true)]))
    results["reward_modulated"]["updates"] = rm.updates
    results["reward_modulated"]["reward_log_summary"] = {
        "n_events": len(reward_log),
        "n_correct": int(sum(1 for r in reward_log if r["correct"])),
        "n_incorrect": int(sum(1 for r in reward_log if not r["correct"])),
        "mean_reward": float(np.mean([r["reward"] for r in reward_log])) if reward_log else None,
    }

    # Negative control: shuffled labels (should be near chance if decoder is not leaking/overfitting badly)
    if include_negative_control:
        rng = np.random.default_rng(seed + 777)
        shuffled_train_labels = list(train_ds["labels"])
        rng.shuffle(shuffled_train_labels)
        sm_shuf = SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed)
        sm_shuf.fit(train_ds["observations"], shuffled_train_labels)
        results["negative_control_shuffled_labels_softmax"] = evaluate_decoder(sm_shuf, test_ds["observations"], test_ds["labels"], stimuli, with_ci=True, n_boot=n_boot, seed=seed)
        results["negative_control_shuffled_labels_softmax"]["control"] = "train_labels_shuffled"
        results["negative_control_shuffled_labels_softmax"]["expected_behavior"] = "near_chance"

    elapsed = time.time() - t0

    # Compact replay examples for UI (controller report only; includes labels/predictions)
    replay_examples = []
    max_examples = min(6, len(test_ds["observations"]))
    for i in range(max_examples):
        obs = test_ds["observations"][i]
        label = test_ds["labels"][i]
        pred_info = None
        if "softmax_supervised" in results and "predictions" in results["softmax_supervised"]:
            preds = results["softmax_supervised"]["predictions"]
            if i < len(preds):
                pred_info = {"model": "softmax_supervised", "predicted_label": preds[i], "correct": preds[i] == label}
        replay_examples.append(_compact_replay_snapshot(obs, label, "test", pred_info))

    notes = [
        "Synthetic simulation only. No real EEG/brain data.",
        "Decoder receives observation gateway output only (no stimulus label, no simulator internals).",
        "Reward-modulated decoder uses decoder-side reward update (not biological STDP in simulator).",
        "Bootstrap confidence intervals are approximate (test-trial resampling, small n).",
    ]
    if evaluation_mode == "held_out_config":
        notes.append("HELD-OUT-CONFIG evaluation: test data generated from a DIFFERENT network config/realization than training.")
        notes.append("This is a stronger generalisation check than same-config seed splits, but still synthetic and limited.")
    else:
        notes.append("WITHIN-CONFIG evaluation: test trials use different seeds but the SAME network config as training.")
        notes.append("This is NOT a cross-config generalisation claim.")
    if include_negative_control:
        notes.append("Negative control included: shuffled training labels should degrade toward chance (not proof of no leakage).")

    train_records = [dict(r, split="train") for r in train_ds.get("records", [])]
    test_records = [dict(r, split="test", held_out_config=(evaluation_mode == "held_out_config")) for r in test_ds.get("records", [])]

    return {
        "experiment_id": "exp_" + uuid.uuid4().hex[:10],
        "status": "ok",
        "created_at_unix": time.time(),
        "config": config.to_dict(),
        "test_config": test_cfg.to_dict(),
        "evaluation_mode": evaluation_mode,
        "modality": modality,
        "stimuli": stimuli,
        "repeats_train": repeats_train,
        "repeats_test": repeats_test,
        "n_train": len(train_ds["labels"]),
        "n_test": len(test_ds["labels"]),
        "seed": seed,
        "reward_config": {"reward_correct": reward_correct, "reward_incorrect": reward_incorrect},
        "elapsed_seconds": elapsed,
        "results": results,
        "trial_records": train_records + test_records,
        "replay_examples": replay_examples,
        "notes": notes,
    }
