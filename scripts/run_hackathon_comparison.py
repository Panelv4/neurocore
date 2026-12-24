#!/usr/bin/env python3
"""Neurocore hackathon controlled comparison (Phases 2-4).

Controlled three-way comparison on identical datasets/splits/evaluation conditions:
  1. Random baseline (+ majority / rate-centroid context baselines)
  2. Supervised baseline (softmax primary, MLP secondary) + shuffled-label negative control
  3. Neurocore reward-modulated learning (as-implemented baseline + ablations)

Design follows EXPERIMENT_PROTOCOL.md (frozen before this run):
  - 5 seeds x 2 encoding conditions x {within, held-out, held-out x noise} evaluations
  - length-matched stimulus set S1 (controls Phase-12 length confound)
  - balanced accuracy + macro-F1 + accuracy, trial-level bootstrap CIs (approximate)
  - seed-level paired contrasts with bootstrap CIs
  - reward ablations implemented as SUBCLASSES in this file only; existing model
    files are NOT modified.

ALL DATA ARE SYNTHETIC (spiking simulator). No real EEG is used or validated.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/run_hackathon_comparison.py           # full run
  PYTHONPATH=. .venv/bin/python scripts/run_hackathon_comparison.py --quick   # smoke test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import (  # noqa: E402
    NetworkConfig,
    StimulusConfig,
    SynapseConfig,
    Simulator,
)
from neurocore.observation_gateway.gateway import (  # noqa: E402
    export_observation,
    FORBIDDEN_FIELDS,
)
from neurocore.decoder.baselines import (  # noqa: E402
    RandomDecoder,
    MajorityDecoder,
    RateCentroidDecoder,
)
from neurocore.decoder.temporal import SoftmaxDecoder  # noqa: E402
from neurocore.decoder.classical import MLPDecoder  # noqa: E402
from neurocore.decoder.reward import RewardModulatedDecoder  # noqa: E402
from neurocore.decoder.base import (  # noqa: E402
    Prediction,
    extract_observation_features,
    align_feature_vector,
)

# ---------------------------------------------------------------------------
# Protocol constants (EXPERIMENT_PROTOCOL.md)
# ---------------------------------------------------------------------------

STIMULI = ["bark", "clam", "dune", "frog", "hawk", "limp", "nest", "pond", "reef", "swim"]
SEEDS = [11, 22, 33, 44, 55]
ENCODINGS = ["A_fixed_global", "B_topology_randomized"]
NOISE_MULTS = [1.0, 1.5, 2.0, 3.0]
BASE_NOISE_MV = 0.8
MODALITY = "extracellular_sim"
FEATURE_MODE = "combined"
FEATURE_SET = "neuron_index"
CHANCE = 0.10
NOTICE = "SYNTHETIC SIMULATION ONLY - NO REAL EEG"

ALL_METHODS = [
    "random",
    "majority",
    "rate_centroid",
    "softmax",
    "mlp",
    "softmax_labelshuffle",
    "reward_full",
    "reward_pure",
    "reward_shuffled",
    "reward_zero",
    "reward_full_x5",
    "reward_greedy_eval",
]
PRIMARY_METHODS = ["random", "softmax", "reward_full"]

METHOD_FAMILY = {
    "random": "baseline",
    "majority": "baseline",
    "rate_centroid": "supervised_simple",
    "softmax": "supervised",
    "mlp": "supervised",
    "softmax_labelshuffle": "negative_control",
    "reward_full": "reward",
    "reward_pure": "reward_ablation",
    "reward_shuffled": "reward_ablation",
    "reward_zero": "reward_ablation",
    "reward_full_x5": "reward_ablation",
    "reward_greedy_eval": "reward_ablation",
}

# Preregistered paired contrasts (seed-level)
CONTRASTS = [
    ("reward_full", "softmax"),
    ("reward_full", "random"),
    ("reward_pure", "reward_full"),
    ("reward_full_x5", "reward_full"),
    ("reward_greedy_eval", "reward_full"),
    ("reward_shuffled", "reward_zero"),
    ("softmax", "softmax_labelshuffle"),
    ("reward_full", "reward_shuffled"),
]

PRIMARY_CELLS = [
    ("A_fixed_global", "within"),
    ("A_fixed_global", "heldout"),
    ("B_topology_randomized", "within"),
    ("B_topology_randomized", "heldout"),
]


def stable_seed(*parts: Any) -> int:
    """Process-stable (reproducible across runs) 32-bit seed from parts."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:8], 16)


# ---------------------------------------------------------------------------
# Reward variants (experiment-script subclasses; existing model untouched)
# ---------------------------------------------------------------------------


class RewardVariant(RewardModulatedDecoder):
    """Ablation/probe variants of RewardModulatedDecoder.

    - hint_scale: weight of the hybrid supervised hint (parent hardcodes 0.2).
    - reward_override="zero": always reward 0 (no-signal control; weights frozen).
    - reward_queue: precomputed reward sequence consumed per feedback event
      (yoked-permuted reward control: distribution preserved, contingency broken).
    - enable_greedy_eval(): disable epsilon-greedy at prediction time (call AFTER
      training so training stays identical to reward_full).
    """

    def __init__(self, *args: Any, hint_scale: float = 0.2,
                 reward_override: Optional[str] = None,
                 reward_queue: Optional[List[float]] = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.hint_scale = float(hint_scale)
        self.reward_override = reward_override
        self.reward_queue = list(reward_queue) if reward_queue is not None else None
        self._queue_i = 0
        self.greedy_eval = False

    def enable_greedy_eval(self) -> None:
        self.greedy_eval = True

    def _resolve_reward(self, reward: float) -> float:
        if self.reward_override == "zero":
            return 0.0
        if self.reward_queue is not None:
            r = self.reward_queue[self._queue_i] if self._queue_i < len(self.reward_queue) else 0.0
            self._queue_i += 1
            return float(r)
        return float(reward)

    def apply_feedback(self, correct_label: str, reward: float) -> None:
        # Mirrors RewardModulatedDecoder.apply_feedback with controllable hint
        # scale and reward substitution. (Existing model file not modified.)
        if not self._pending or self._last_x is None or self._last_probs is None or self._last_pred_idx is None:
            return
        if correct_label not in self.label_to_idx:
            return
        self._ensure_init(len(self._last_x))
        reward = self._resolve_reward(reward)
        x = self._last_x
        k = len(self.labels)
        y_idx = self.label_to_idx[correct_label]
        pred_idx = self._last_pred_idx
        action_onehot = np.zeros(k, dtype=np.float64)
        action_onehot[pred_idx] = 1.0
        baseline = self._last_probs
        eligibility = action_onehot - baseline
        grad_W = np.outer(x, eligibility) * float(reward)
        grad_b = eligibility * float(reward)
        if self.hint_scale > 0.0 and reward > 0 and pred_idx == y_idx:
            target = np.zeros(k, dtype=np.float64)
            target[y_idx] = 1.0
            grad_W += self.hint_scale * np.outer(x, (target - baseline)) * float(reward)
            grad_b += self.hint_scale * (target - baseline) * float(reward)
        assert self.W is not None and self.b is not None
        self.W += self.lr * grad_W
        self.b += self.lr * grad_b
        self.updates += 1
        self._pending = False

    def predict(self, obs: Dict[str, Any]) -> Prediction:
        if not self.greedy_eval:
            return super().predict(obs)
        # Greedy copy of the parent predict (no epsilon branch).
        x = extract_observation_features(
            obs, feature_mode=self.feature_mode, feature_set=self.feature_set
        ).astype(np.float64)
        if self.W is not None:
            x = align_feature_vector(x, self.W.shape[0]).astype(np.float64)
        self._ensure_init(len(x))
        xs = self._scale(x)
        logits = xs @ self.W + self.b
        z = logits - np.max(logits)
        e = np.exp(z)
        probs_arr = e / np.clip(e.sum(), 1e-9, None)
        pred_idx = int(np.argmax(probs_arr))
        pred = self.labels[pred_idx]
        probs = {label: float(probs_arr[i]) for label, i in self.label_to_idx.items()}
        self._last_x = xs
        self._last_probs = probs_arr
        self._last_pred_idx = pred_idx
        self._pending = True
        return Prediction(
            trial_id=str(obs.get("trial_id", "")),
            predicted_label=pred,
            confidence=float(probs_arr[pred_idx]),
            model_name=self.name,
            model_version=self.version,
            probabilities=probs,
            metadata={"learning": "reward_modulated_greedy_eval", "pending_feedback": True},
        )


# ---------------------------------------------------------------------------
# Config builders
# ---------------------------------------------------------------------------


def encoding_params(encoding: str, seed: int) -> Tuple[str, int]:
    if encoding == "A_fixed_global":
        return "fixed_global", 0
    if encoding == "B_topology_randomized":
        return "topology_randomized", int(seed) + 1000
    raise ValueError(encoding)


def make_base_config(seed: int, encoding: str) -> NetworkConfig:
    mode, mapping_seed = encoding_params(encoding, seed)
    stim = StimulusConfig(encoding_mode=mode, mapping_seed=mapping_seed)
    return NetworkConfig(
        n_excitatory=80, n_inhibitory=20, dt_ms=1.0, duration_ms=300,
        seed=int(seed), model="lif", noise_std_mv=BASE_NOISE_MV, stimulus=stim,
    )


def make_held_out_config(base: NetworkConfig, seed: int, encoding: str,
                         noise_mult: float = 1.0) -> NetworkConfig:
    """Held-out config that PRESERVES encoding fields.

    (The existing runner._make_held_out_config silently rebuilds StimulusConfig
    without encoding_mode/mapping_seed, resetting them to defaults - a defect
    found in the Phase-1 audit. This helper fixes it for this experiment.)
    """
    mode, mapping_seed = encoding_params(encoding, seed + 7919)
    rng = np.random.default_rng(int(seed) + 99991)
    noise = float(max(0.1, base.noise_std_mv + rng.uniform(-0.35, 0.35))) * float(noise_mult)
    syn = SynapseConfig(
        weight_exc_nA=float(max(0.5, base.synapse.weight_exc_nA * float(rng.uniform(0.8, 1.25)))),
        weight_inh_nA=float(min(-0.5, base.synapse.weight_inh_nA * float(rng.uniform(0.8, 1.25)))),
        p_exc=float(min(0.5, max(0.05, base.synapse.p_exc * float(rng.uniform(0.8, 1.2))))),
        p_inh=float(min(0.5, max(0.03, base.synapse.p_inh * float(rng.uniform(0.8, 1.2))))),
        delay_min_ms=base.synapse.delay_min_ms,
        delay_max_ms=base.synapse.delay_max_ms,
        weight_jitter=base.synapse.weight_jitter,
    )
    stim = StimulusConfig(
        input_neurons=base.stimulus.input_neurons,
        pulse_current_nA=float(max(5.0, base.stimulus.pulse_current_nA * float(rng.uniform(0.85, 1.2)))),
        pulse_width_ms=base.stimulus.pulse_width_ms,
        pulse_jitter_ms=base.stimulus.pulse_jitter_ms,
        background_rate_hz=float(max(0.5, base.stimulus.background_rate_hz * float(rng.uniform(0.7, 1.4)))),
        background_weight_mv=float(max(0.2, base.stimulus.background_weight_mv * float(rng.uniform(0.7, 1.4)))),
        encoding_mode=mode,
        mapping_seed=mapping_seed,
    )
    return NetworkConfig(
        n_excitatory=base.n_excitatory, n_inhibitory=base.n_inhibitory,
        dt_ms=base.dt_ms, duration_ms=base.duration_ms,
        seed=int(seed) + 99991, model=base.model,
        synapse=syn, stimulus=stim, noise_std_mv=noise,
        lif=base.lif, alif=base.alif,
    )


# ---------------------------------------------------------------------------
# Dataset generation (one dataset per (seed, encoding), shared by all methods)
# ---------------------------------------------------------------------------


def _opaque_trial_id(split_id: str, split: str, index: int, salt: int) -> str:
    raw = f"{split_id}|{split}|{index}|{salt}"
    return "hx_" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def generate_block(sim: Simulator, stimuli: List[str], n_per_class: int, split: str,
                   split_id: str, seed_base: int) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
    plan: List[Tuple[str, int]] = [(s, r) for s in stimuli for r in range(n_per_class)]
    rng = np.random.default_rng(seed_base)
    rng.shuffle(plan)
    observations: List[Dict[str, Any]] = []
    labels: List[str] = []
    trial_ids: List[str] = []
    for i, (stim, rep) in enumerate(plan):
        trial_id = _opaque_trial_id(split_id, split, i, seed_base + rep)
        trial_seed = seed_base + rep * 1000 + i
        trial = sim.run_trial(stimulus=stim, trial_id=trial_id, trial_seed=trial_seed)
        obs = export_observation(trial, modality=MODALITY)
        for forbidden in FORBIDDEN_FIELDS:
            if forbidden in obs:
                raise RuntimeError(f"gateway leakage: {forbidden}")
        obs["trial_id"] = trial_id
        observations.append(obs)
        labels.append(stim)
        trial_ids.append(trial_id)
    return observations, labels, trial_ids


def generate_datasets(seed: int, encoding: str, cfg: NetworkConfig, n_train: int,
                      n_val: int, n_test: int, noise_mults: List[float]) -> Dict[str, Any]:
    split_id = f"hx_{encoding}_{seed}"
    held = make_held_out_config(cfg, seed, encoding, noise_mult=1.0)
    train_sim = Simulator(cfg)
    held_sim = Simulator(held)

    out: Dict[str, Any] = {"split_id": split_id, "encoding": encoding, "seed": seed}
    out["train"] = generate_block(train_sim, STIMULI, n_train, "train", split_id, seed * 100 + 1000)
    out["val"] = generate_block(train_sim, STIMULI, n_val, "val", split_id, seed * 100 + 5000)
    out["within"] = generate_block(train_sim, STIMULI, n_test, "within", split_id, seed * 100 + 9000)
    # held-out uses the SAME trial seeds at every noise level (paired noise design)
    out["heldout"] = generate_block(held_sim, STIMULI, n_test, "heldout", split_id, seed * 100 + 13000)
    for mult in noise_mults:
        if mult == 1.0:
            out[f"noise_{mult}"] = out["heldout"]
            continue
        held_n = make_held_out_config(cfg, seed, encoding, noise_mult=mult)
        sim_n = Simulator(held_n)
        out[f"noise_{mult}"] = generate_block(sim_n, STIMULI, n_test, f"noise{mult}",
                                              split_id, seed * 100 + 13000)

    # integrity: identical trial-id lists are what every method receives
    out["integrity"] = {
        name: hashlib.sha256("|".join(block[2]).encode("utf-8")).hexdigest()
        for name, block in out.items() if isinstance(block, tuple)
    }
    out["held_out_config"] = held.to_dict()
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def metrics_from_indices(yt: np.ndarray, yp: np.ndarray, k: int) -> Dict[str, float]:
    acc = float(np.mean(yt == yp))
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (yt, yp), 1)
    support = cm.sum(axis=1)
    diag = np.diag(cm).astype(np.float64)
    recall = np.divide(diag, support, out=np.zeros(k), where=support > 0)
    present = support > 0
    bal = float(recall[present].mean()) if present.any() else 0.0
    pred_sum = cm.sum(axis=0).astype(np.float64)
    precision = np.divide(diag, pred_sum, out=np.zeros(k), where=pred_sum > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(k),
                   where=(precision + recall) > 0)
    macro = float(f1[present].mean()) if present.any() else 0.0
    return {"accuracy": acc, "balanced_accuracy": bal, "macro_f1": macro}


def evaluate_predictions(y_true: List[str], y_pred: List[str], labels: List[str],
                         n_boot: int, seed: int) -> Dict[str, Any]:
    unknown = set(y_pred) - set(labels)
    if unknown:
        raise ValueError(f"predictions contain labels outside the stimulus set: {unknown}")
    label_idx = {l: i for i, l in enumerate(labels)}
    yt = np.array([label_idx[y] for y in y_true], dtype=np.int64)
    yp = np.array([label_idx[y] for y in y_pred], dtype=np.int64)
    k = len(labels)
    base = metrics_from_indices(yt, yp, k)
    rng = np.random.default_rng(seed)
    n = len(yt)
    names = list(base.keys())
    boot = {m: np.empty(n_boot, dtype=np.float64) for m in names}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals = metrics_from_indices(yt[idx], yp[idx], k)
        for m in names:
            boot[m][b] = vals[m]
    out: Dict[str, Any] = dict(base)
    for m in names:
        out[f"{m}_ci_low"] = float(np.quantile(boot[m], 0.025))
        out[f"{m}_ci_high"] = float(np.quantile(boot[m], 0.975))
    out["n"] = n
    return out


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def train_reward(dec: RewardVariant, train_obs: List[Dict[str, Any]], train_y: List[str],
                 passes: int = 1, curve_every: int = 25) -> Dict[str, Any]:
    dec.observe_for_scaling(train_obs)
    curve: List[Tuple[int, float]] = []
    rewards_recorded: List[float] = []
    total = 0
    cum_correct = 0
    for _p in range(passes):
        for obs, label in zip(train_obs, train_y):
            pred = dec.predict(obs)
            correct = pred.predicted_label == label
            reward = 1.0 if correct else -1.0
            dec.apply_feedback(correct_label=label, reward=reward)
            rewards_recorded.append(reward)
            total += 1
            cum_correct += int(correct)
            if total % curve_every == 0:
                curve.append((total, cum_correct / total))
    return {
        "curve": curve,
        "rewards_pass1": rewards_recorded[: len(train_obs)],
        "train_acc_final": cum_correct / max(1, total),
        "updates": dec.updates,
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return "unknown"


def run(args: argparse.Namespace) -> Dict[str, Any]:
    seeds = SEEDS[: args.n_seeds] if args.quick else SEEDS
    n_train, n_val, n_test = (10, 5, 10) if args.quick else (args.n_train, args.n_val, args.n_test)
    noise_mults = [1.0, 2.0] if args.quick else NOISE_MULTS
    n_boot = 200 if args.quick else args.n_boot
    methods = list(ALL_METHODS)

    config: Dict[str, Any] = {
        "protocol": "EXPERIMENT_PROTOCOL.md",
        "quick": bool(args.quick),
        "stimuli": STIMULI,
        "seeds": seeds,
        "encodings": ENCODINGS,
        "noise_mults": noise_mults,
        "base_noise_mv": BASE_NOISE_MV,
        "modality": MODALITY,
        "feature_mode": FEATURE_MODE,
        "feature_set": FEATURE_SET,
        "splits": {"n_train_per_class": n_train, "n_val_per_class": n_val,
                   "n_test_per_class": n_test},
        "n_boot": n_boot,
        "methods": methods,
        "chance": CHANCE,
        "hyperparameters": {
            "softmax": {"lr": 0.05, "epochs": 500, "l2": 0.01},
            "mlp": {"hidden": 32, "lr": 0.01, "epochs": 400, "l2": 0.001},
            "reward": {"lr": 0.01, "eps": 0.05, "hint": 0.2, "passes": 1,
                       "reward_full_x5_passes": 5},
        },
        "notice": NOTICE,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "started_at_unix": time.time(),
    }

    long_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    t_start = time.time()

    for encoding in ENCODINGS:
        for seed in seeds:
            t0 = time.time()
            print(f"=== {encoding} | seed {seed}: generating datasets ===", flush=True)
            base_cfg = make_base_config(seed, encoding)
            try:
                ds = generate_datasets(seed, encoding, base_cfg, n_train, n_val, n_test,
                                       noise_mults)
            except Exception as e:  # pragma: no cover
                failures.append({"stage": "generate", "cell": f"{encoding}/{seed}",
                                 "error": repr(e), "tb": traceback.format_exc()})
                print(f"  FAILED generation: {e!r}", flush=True)
                continue

            train_obs, train_y, _train_ids = ds["train"]
            split_hashes: Dict[str, str] = dict(ds["integrity"])

            fitted: Dict[str, Any] = {}
            reward_train_info: Dict[str, Any] = {}
            try:
                fitted["random"] = RandomDecoder(labels=STIMULI, seed=seed)
                fitted["random"].fit(train_obs, train_y)

                maj = MajorityDecoder(labels=STIMULI)
                maj.fit(train_obs, train_y)
                fitted["majority"] = maj

                rc = RateCentroidDecoder(feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                rc.fit(train_obs, train_y)
                fitted["rate_centroid"] = rc

                sm = SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed,
                                    feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                sm.fit(train_obs, train_y)
                fitted["softmax"] = sm

                mlp = MLPDecoder(hidden_size=32, lr=0.01, epochs=400, l2=0.001, seed=seed,
                                 feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                mlp.fit(train_obs, train_y)
                fitted["mlp"] = mlp

                rng_shuf = np.random.default_rng(seed + 999)
                shuffled_y = list(train_y)
                rng_shuf.shuffle(shuffled_y)
                sm_shuf = SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed,
                                         feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                sm_shuf.fit(train_obs, shuffled_y)
                fitted["softmax_labelshuffle"] = sm_shuf

                # reward_full (as-implemented baseline) trained first because
                # reward_shuffled yokes its recorded reward sequence
                rf = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.2,
                                   feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                info = train_reward(rf, train_obs, train_y, passes=1)
                fitted["reward_full"] = rf
                reward_train_info["reward_full"] = info
                yoked = np.array(info["rewards_pass1"], dtype=np.float64)
                rng_perm = np.random.default_rng(stable_seed("perm", encoding, seed))
                permuted = [float(v) for v in yoked[rng_perm.permutation(len(yoked))]]

                rp = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.0,
                                   feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                reward_train_info["reward_pure"] = train_reward(rp, train_obs, train_y, passes=1)
                fitted["reward_pure"] = rp

                rs = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.0,
                                   reward_queue=permuted, feature_mode=FEATURE_MODE,
                                   feature_set=FEATURE_SET)
                reward_train_info["reward_shuffled"] = train_reward(rs, train_obs, train_y, passes=1)
                fitted["reward_shuffled"] = rs

                rz = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.0,
                                   reward_override="zero", feature_mode=FEATURE_MODE,
                                   feature_set=FEATURE_SET)
                reward_train_info["reward_zero"] = train_reward(rz, train_obs, train_y, passes=1)
                fitted["reward_zero"] = rz

                rx5 = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.2,
                                    feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                reward_train_info["reward_full_x5"] = train_reward(rx5, train_obs, train_y, passes=5)
                fitted["reward_full_x5"] = rx5

                # greedy-eval probe: trained EXACTLY like reward_full (same seed,
                # same data, same exploratory training), then evaluated greedily
                rg = RewardVariant(labels=STIMULI, lr=0.01, seed=seed, hint_scale=0.2,
                                   feature_mode=FEATURE_MODE, feature_set=FEATURE_SET)
                reward_train_info["reward_greedy_eval"] = train_reward(rg, train_obs, train_y,
                                                                      passes=1)
                rg.enable_greedy_eval()
                fitted["reward_greedy_eval"] = rg
            except Exception as e:  # pragma: no cover
                failures.append({"stage": "train", "cell": f"{encoding}/{seed}",
                                 "error": repr(e), "tb": traceback.format_exc()})
                print(f"  FAILED training: {e!r}", flush=True)
                continue

            for mid, info in reward_train_info.items():
                for (evt, acc) in info["curve"]:
                    curve_rows.append({"encoding": encoding, "seed": seed, "method": mid,
                                       "event": int(evt), "online_train_acc": float(acc)})

            eval_conditions = (["within", "heldout"]
                               + [f"noise_{m}" for m in noise_mults if m != 1.0])
            for ci, cond in enumerate(eval_conditions):
                te_obs, te_y, _te_ids = ds[cond]
                for mi, mid in enumerate(methods):
                    dec = fitted[mid]
                    preds = [dec.predict(o).predicted_label for o in te_obs]
                    m = evaluate_predictions(te_y, preds, STIMULI, n_boot=n_boot,
                                             seed=stable_seed("boot", encoding, seed, ci, mi))
                    row: Dict[str, Any] = {
                        "encoding": encoding,
                        "seed": seed,
                        "condition": cond,
                        "method": mid,
                        "family": METHOD_FAMILY[mid],
                        "n_train": len(train_y),
                        "n_test": m.pop("n"),
                        "train_hash": split_hashes["train"],
                        "test_hash": split_hashes.get(cond, split_hashes.get("heldout", "")),
                        "notice": NOTICE,
                    }
                    row.update(m)
                    long_rows.append(row)
            dt = time.time() - t0
            print(f"  done in {dt:.1f}s ({len(long_rows)} rows so far)", flush=True)
            del ds, train_obs, fitted

    config["elapsed_seconds"] = time.time() - t_start
    config["n_result_rows"] = len(long_rows)
    config["failures"] = failures
    return {"config": config, "long_rows": long_rows, "curve_rows": curve_rows}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def aggregate(long_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    import pandas as pd

    df = pd.DataFrame(long_rows)
    metric_cols = ["accuracy", "balanced_accuracy", "macro_f1"]
    group_cols = ["encoding", "condition", "method", "family"]

    summary_rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(group_cols):
        row: Dict[str, Any] = dict(zip(group_cols, keys))
        row["n_seeds"] = int(g["seed"].nunique())
        for m in metric_cols:
            vals = g[m].astype(float).values
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_min"] = float(np.min(vals))
            row[f"{m}_max"] = float(np.max(vals))
            rng = np.random.default_rng(stable_seed("seedboot", keys, m))
            boots = np.array([np.mean(vals[rng.integers(0, len(vals), len(vals))])
                              for _ in range(10000)])
            row[f"{m}_mean_ci_low"] = float(np.quantile(boots, 0.025))
            row[f"{m}_mean_ci_high"] = float(np.quantile(boots, 0.975))
        row["chance"] = CHANCE
        summary_rows.append(row)

    contrast_rows: List[Dict[str, Any]] = []
    for (enc, cond) in PRIMARY_CELLS:
        sub = df[(df.encoding == enc) & (df.condition == cond)]
        if sub.empty:
            continue
        for (a, b) in CONTRASTS:
            sa = sub[sub.method == a].set_index("seed")
            sb = sub[sub.method == b].set_index("seed")
            common = sorted(set(sa.index) & set(sb.index))
            if not common:
                continue
            row = {"encoding": enc, "condition": cond, "method_a": a, "method_b": b,
                   "contrast": f"{a} - {b}", "n_seeds": len(common),
                   "seeds": ",".join(str(s) for s in common)}
            for m in metric_cols:
                d = np.array([float(sa.loc[s, m]) - float(sb.loc[s, m]) for s in common])
                rng = np.random.default_rng(stable_seed("contrast", enc, cond, a, b, m))
                boots = np.array([np.mean(d[rng.integers(0, len(d), len(d))])
                                  for _ in range(10000)])
                row[f"{m}_diff_mean"] = float(np.mean(d))
                row[f"{m}_diff_sd"] = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
                row[f"{m}_diff_ci_low"] = float(np.quantile(boots, 0.025))
                row[f"{m}_diff_ci_high"] = float(np.quantile(boots, 0.975))
                row[f"{m}_n_positive"] = int(np.sum(d > 0))
            contrast_rows.append(row)

    slope_rows: List[Dict[str, Any]] = []
    noise_df = df[df.condition.str.startswith("noise_") | (df.condition == "heldout")].copy()
    noise_df["noise_mult"] = noise_df["condition"].map(
        lambda c: 1.0 if c == "heldout" else float(c.split("_")[1]))
    for keys, g in noise_df.groupby(["encoding", "seed", "method"]):
        g = g.sort_values("noise_mult")
        if g["noise_mult"].nunique() < 2:
            continue
        x = g["noise_mult"].values.astype(float)
        y = g["balanced_accuracy"].values.astype(float)
        slope_rows.append({
            "encoding": keys[0], "seed": keys[1], "method": keys[2],
            "balanced_acc_noise_slope": float(np.polyfit(x, y, 1)[0]),
            "bal_acc_at_1.0": float(y[int(np.argmin(np.abs(x - 1.0)))]),
            "bal_acc_at_max": float(y[int(np.argmax(x))]),
        })

    def mean_for(method: str, cond: str) -> float:
        sub = df[(df.method == method) & (df.condition == cond)]
        return float(sub["balanced_accuracy"].mean()) if len(sub) else float("nan")

    validity = {
        "chance": CHANCE,
        "random_within_mean_bal_acc": mean_for("random", "within"),
        "random_heldout_mean_bal_acc": mean_for("random", "heldout"),
        "labelshuffle_within_mean_bal_acc": mean_for("softmax_labelshuffle", "within"),
        "labelshuffle_heldout_mean_bal_acc": mean_for("softmax_labelshuffle", "heldout"),
        "reward_zero_within_mean_bal_acc": mean_for("reward_zero", "within"),
        "notes": [
            "random and softmax_labelshuffle should be near chance (0.10).",
            "reward_zero keeps weights frozen at init (near-chance, non-learning control).",
        ],
    }
    return {"summary_rows": summary_rows, "contrast_rows": contrast_rows,
            "slope_rows": slope_rows, "validity": validity, "dataframe": df}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------


def make_plots(df, curve_rows: List[Dict[str, Any]], plotdir: Path) -> List[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "figure.dpi": 120, "savefig.dpi": 300, "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "DejaVu Sans",
    })
    written: List[str] = []
    colors = {"random": "#888888", "majority": "#bbbbbb", "rate_centroid": "#7f7f7f",
              "softmax": "#1f77b4", "mlp": "#17becf", "softmax_labelshuffle": "#2ca02c",
              "reward_full": "#d62728", "reward_pure": "#ff7f0e",
              "reward_shuffled": "#9467bd", "reward_zero": "#c7c7c7",
              "reward_full_x5": "#8c564b", "reward_greedy_eval": "#e377c2"}

    def _save(fig, name: str) -> None:
        for ext in ("png", "pdf"):
            p = plotdir / f"{name}.{ext}"
            fig.savefig(p, bbox_inches="tight")
            written.append(str(p))
        plt.close(fig)

    # ---- Fig 1: primary comparison (4 cells x 3 methods) ----
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    offsets = {"random": -0.22, "softmax": 0.0, "reward_full": 0.22}
    for ax, (metric, title) in zip(axes, [("balanced_accuracy", "Balanced accuracy"),
                                          ("macro_f1", "Macro-F1")]):
        xlabels = []
        for i, (enc, cond) in enumerate(PRIMARY_CELLS):
            sub = df[(df.encoding == enc) & (df.condition == cond)]
            if sub.empty:
                continue
            xlabels.append(f"{enc.split('_')[0]}\n{cond}")
            for meth in PRIMARY_METHODS:
                mrows = sub[sub.method == meth]
                if mrows.empty:
                    continue
                vals = mrows[metric].values.astype(float)
                x = i + offsets[meth]
                jitter = np.linspace(-0.05, 0.05, len(vals)) if len(vals) > 1 else np.array([0.0])
                ax.plot(x + jitter, vals, "o", color=colors[meth], alpha=0.45, ms=3.5, zorder=2)
                ax.errorbar(x, np.mean(vals),
                            yerr=np.std(vals, ddof=1) if len(vals) > 1 else 0,
                            fmt="D", color=colors[meth], ms=5, capsize=3, lw=1.4, zorder=3)
        ax.axhline(CHANCE, color="black", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels)
        ax.set_title(title)
        ax.set_ylim(-0.02, 1.02)
        if metric == "balanced_accuracy":
            ax.set_ylabel("Score")
    handles = [plt.Line2D([], [], marker="D", ls="", color=colors[m], label=m)
               for m in PRIMARY_METHODS]
    axes[1].legend(handles=handles, loc="lower right", frameon=False)
    fig.suptitle("Controlled comparison on identical splits (mean ± SD across seeds; dots = seeds; dashed = chance)",
                 fontsize=9, y=1.02)
    fig.tight_layout()
    _save(fig, "fig1_primary_comparison")

    # ---- Fig 2: noise robustness ----
    noise_df = df[df.condition.str.startswith("noise_") | (df.condition == "heldout")].copy()
    noise_df["noise_mult"] = noise_df["condition"].map(
        lambda c: 1.0 if c == "heldout" else float(c.split("_")[1]))
    show_methods = ["random", "softmax", "reward_full", "reward_pure"]
    fig, axes = plt.subplots(1, len(ENCODINGS), figsize=(7.4, 3.0), sharey=True)
    if len(ENCODINGS) == 1:
        axes = [axes]
    for ax, enc in zip(axes, ENCODINGS):
        for meth in show_methods:
            sub = noise_df[(noise_df.encoding == enc) & (noise_df.method == meth)]
            if sub.empty:
                continue
            g = sub.groupby("noise_mult")["balanced_accuracy"]
            xs = np.array(sorted(g.mean().index), dtype=float)
            means = np.array([float(g.mean().loc[x]) for x in xs])
            sds = np.array([float(g.std().loc[x]) if g.count().loc[x] > 1 else 0.0 for x in xs])
            ax.plot(xs, means, "-o", color=colors[meth], ms=3.5, lw=1.4, label=meth)
            ax.fill_between(xs, means - sds, means + sds, color=colors[meth], alpha=0.12)
        ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
        ax.set_title(enc)
        ax.set_xlabel("Noise multiplier (held-out config)")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Balanced accuracy")
    axes[-1].legend(loc="lower left", frameon=False)
    fig.suptitle("Noise robustness on held-out configurations (mean ± SD across seeds)",
                 fontsize=9, y=1.02)
    fig.tight_layout()
    _save(fig, "fig2_noise_robustness")

    # ---- Fig 3: reward ablation on primary cells ----
    ablation_methods = ["random", "softmax", "reward_full", "reward_pure", "reward_shuffled",
                        "reward_zero", "reward_full_x5", "reward_greedy_eval"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    width = 0.11
    for i, (enc, cond) in enumerate(PRIMARY_CELLS):
        sub = df[(df.encoding == enc) & (df.condition == cond)]
        if sub.empty:
            continue
        for mi, meth in enumerate(ablation_methods):
            mrows = sub[sub.method == meth]
            if mrows.empty:
                continue
            vals = mrows["balanced_accuracy"].values.astype(float)
            x = i + (mi - (len(ablation_methods) - 1) / 2) * width
            ax.bar(x, np.mean(vals), width=width * 0.92,
                   color=colors.get(meth, "#333333"), alpha=0.85,
                   yerr=np.std(vals, ddof=1) if len(vals) > 1 else 0, capsize=1.5)
    ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
    ax.set_xticks(range(len(PRIMARY_CELLS)))
    ax.set_xticklabels([f"{e.split('_')[0]}\n{c}" for e, c in PRIMARY_CELLS])
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.05)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors.get(m, "#333333"), alpha=0.85)
               for m in ablation_methods]
    ax.legend(handles, ablation_methods, loc="upper right", ncol=4, frameon=False, fontsize=7)
    ax.set_title("Reward ablations vs supervised vs random (mean ± SD across seeds; dashed = chance)")
    fig.tight_layout()
    _save(fig, "fig3_reward_ablation")

    # ---- Fig 4: online learning curves ----
    if curve_rows:
        import pandas as pd
        cdf = pd.DataFrame(curve_rows)
        curve_methods = ["reward_full", "reward_pure", "reward_shuffled", "reward_zero",
                         "reward_full_x5"]
        fig, axes = plt.subplots(1, len(ENCODINGS), figsize=(7.4, 3.0), sharey=True)
        if len(ENCODINGS) == 1:
            axes = [axes]
        for ax, enc in zip(axes, ENCODINGS):
            for meth in curve_methods:
                sub = cdf[(cdf.encoding == enc) & (cdf.method == meth)]
                if sub.empty:
                    continue
                g = sub.groupby("event")["online_train_acc"]
                xs = np.array(sorted(g.mean().index), dtype=float)
                means = np.array([float(g.mean().loc[x]) for x in xs])
                sds = np.array([float(g.std().loc[x]) if g.count().loc[x] > 1 else 0.0
                                for x in xs])
                ax.plot(xs, means, "-", color=colors[meth], lw=1.3, label=meth)
                ax.fill_between(xs, means - sds, means + sds, color=colors[meth], alpha=0.10)
            ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
            ax.set_title(enc)
            ax.set_xlabel("Feedback events (training only)")
        axes[0].set_ylabel("Online training accuracy")
        axes[-1].legend(loc="lower right", frameon=False, fontsize=7)
        fig.suptitle("Reward-variant learning curves on the training split (test data never fed back)",
                     fontsize=9, y=1.02)
        fig.tight_layout()
        _save(fig, "fig4_learning_curves")

    # ---- Fig 5: shortcut sensitivity (encoding A vs B, held-out) ----
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    methods_sc = ["random", "rate_centroid", "softmax", "mlp", "reward_full", "reward_pure"]
    x = np.arange(len(methods_sc))
    w = 0.36
    for j, enc in enumerate(ENCODINGS):
        means, sds = [], []
        for meth in methods_sc:
            sub = df[(df.encoding == enc) & (df.condition == "heldout") & (df.method == meth)]
            vals = sub["balanced_accuracy"].values.astype(float)
            means.append(float(np.mean(vals)) if len(vals) else np.nan)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        ax.bar(x + (j - 0.5) * w, means, width=w * 0.92,
               color=["#1f77b4", "#d62728"][j % 2],
               label=f"{enc} (held-out)", yerr=sds, capsize=2, alpha=0.9)
    ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods_sc, rotation=20, ha="right")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("Shortcut sensitivity: fixed-global vs topology-randomized (held-out)")
    fig.tight_layout()
    _save(fig, "fig5_shortcut_sensitivity")

    return written


# ---------------------------------------------------------------------------
# CSV helpers
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Neurocore hackathon controlled comparison")
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "hackathon"))
    ap.add_argument("--quick", action="store_true",
                    help="smoke test (2 seeds, reduced counts; NOT for reporting)")
    ap.add_argument("--n-seeds", type=int, default=5)
    ap.add_argument("--n-train", type=int, default=30)
    ap.add_argument("--n-val", type=int, default=10)
    ap.add_argument("--n-test", type=int, default=20)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    print(NOTICE, flush=True)
    result = run(args)
    config = result["config"]
    long_rows = result["long_rows"]
    curve_rows = result["curve_rows"]

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    if not long_rows:
        print("NO RESULTS PRODUCED - see failures in config", file=sys.stderr)
        (outdir / "hackathon_config.json").write_text(
            json.dumps(config, indent=2, default=str), encoding="utf-8")
        return 2

    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    agg = aggregate(long_rows)

    files: Dict[str, Path] = {
        "config": outdir / "hackathon_config.json",
        "long": outdir / "hackathon_results_long.csv",
        "summary": outdir / "hackathon_summary.csv",
        "contrasts": outdir / "hackathon_paired_contrasts.csv",
        "slopes": outdir / "hackathon_noise_slopes.csv",
        "curves": outdir / "hackathon_learning_curves.csv",
    }
    files["config"].write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    write_csv(files["long"], long_rows)
    write_csv(files["summary"], agg["summary_rows"])
    write_csv(files["contrasts"], agg["contrast_rows"])
    write_csv(files["slopes"], agg["slope_rows"])
    write_csv(files["curves"], curve_rows)

    plot_files = make_plots(agg["dataframe"], curve_rows, plotdir)

    print("\n=== VALIDITY CHECKS ===", flush=True)
    for k, v in agg["validity"].items():
        if isinstance(v, float):
            print(f"  {k}: {v:.3f}", flush=True)
        else:
            print(f"  {k}: {v}", flush=True)
    if config["failures"]:
        print(f"\n!! {len(config['failures'])} failures recorded in config", flush=True)

    manifest: Dict[str, Any] = {
        "notice": NOTICE,
        "git_commit": _git_commit(),
        "generated_at_unix": time.time(),
        "files": {},
        "plots": plot_files,
        "validity": agg["validity"],
        "n_failures": len(config["failures"]),
    }
    for name, p in files.items():
        if p.exists():
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            manifest["files"][name] = {"path": rel, "sha256": sha256_file(p)}
    mpath = outdir / "hackathon_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote {len(files)} CSV/JSON files and {len(plot_files)} plot files to {outdir}",
          flush=True)
    print(f"Manifest: {mpath}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
