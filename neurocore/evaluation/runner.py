from __future__ import annotations

from typing import Any, Dict, List, Optional
import time
import uuid

import numpy as np

from neurocore.simulator.engine import Simulator, NetworkConfig
from neurocore.observation_gateway.gateway import export_observation
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from .metrics import classification_metrics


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
            trial_id = f"ds_{rep}_{i}_{stim}"
            trial_seed = seed + rep * 1000 + i
            trial = sim.run_trial(stimulus=stim, trial_id=trial_id, trial_seed=trial_seed)
            obs = export_observation(trial, modality=modality)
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


def evaluate_decoder(decoder, observations: List[Dict[str, Any]], labels: List[str], stimuli: List[str]) -> Dict[str, Any]:
    preds = []
    t0 = time.time()
    for obs in observations:
        p = decoder.predict(obs)
        preds.append(p.predicted_label)
    dt = time.time() - t0
    metrics = classification_metrics(labels, preds, stimuli)
    metrics["inference_seconds"] = dt
    metrics["predictions"] = preds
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
    results["random"] = evaluate_decoder(random_dec, test_ds["observations"], test_ds["labels"], stimuli)

    # Majority
    maj = MajorityDecoder(labels=stimuli)
    maj.fit(train_ds["observations"], train_ds["labels"])
    results["majority"] = evaluate_decoder(maj, test_ds["observations"], test_ds["labels"], stimuli)

    # Rate centroid
    rc = RateCentroidDecoder()
    rc.fit(train_ds["observations"], train_ds["labels"])
    results["rate_centroid"] = evaluate_decoder(rc, test_ds["observations"], test_ds["labels"], stimuli)

    # Supervised softmax
    sm = SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed)
    sm.fit(train_ds["observations"], train_ds["labels"])
    results["softmax_supervised"] = evaluate_decoder(sm, test_ds["observations"], test_ds["labels"], stimuli)
    results["softmax_supervised"]["train_loss_final"] = float(sm.loss_history[-1]) if sm.loss_history else None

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
    results["reward_modulated"] = evaluate_decoder(rm, test_ds["observations"], test_ds["labels"], stimuli)
    results["reward_modulated"]["train_accuracy_online"] = float(np.mean([a == b for a, b in zip(train_preds, train_true)]))
    results["reward_modulated"]["updates"] = rm.updates
    results["reward_modulated"]["reward_log_summary"] = {
        "n_events": len(reward_log),
        "n_correct": int(sum(1 for r in reward_log if r["correct"])),
        "n_incorrect": int(sum(1 for r in reward_log if not r["correct"])),
        "mean_reward": float(np.mean([r["reward"] for r in reward_log])) if reward_log else None,
    }

    elapsed = time.time() - t0

    notes = [
        "Synthetic simulation only. No real EEG/brain data.",
        "Decoder receives observation gateway output only (no stimulus label, no simulator internals).",
        "Reward-modulated decoder uses decoder-side reward update (not biological STDP in simulator).",
    ]
    if evaluation_mode == "held_out_config":
        notes.append("HELD-OUT-CONFIG evaluation: test data generated from a DIFFERENT network config/realization than training.")
        notes.append("This is a stronger generalisation check than same-config seed splits, but still synthetic and limited.")
    else:
        notes.append("WITHIN-CONFIG evaluation: test trials use different seeds but the SAME network config as training.")
        notes.append("This is NOT a cross-config generalisation claim.")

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
        "elapsed_seconds": elapsed,
        "results": results,
        "trial_records": train_records + test_records,
        "notes": notes,
    }
