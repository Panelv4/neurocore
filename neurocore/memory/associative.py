"""Associative memory experiments using synaptic plasticity in the simulator.

This module implements a computational associative-memory protocol:
- stimuli are presented to the spiking network
- synaptic weights change via STDP (if enabled)
- retrieval is measured by comparing population responses after learning/retention
  to baseline responses

Memory is in network dynamics/synapses, not in an external text store.
This is a synthetic computational experiment, not a biological memory claim.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from neurocore.simulator.engine import Simulator, NetworkConfig, PlasticityConfig
from neurocore.observation_gateway.gateway import export_observation


@dataclass
class AssociativeMemoryConfig:
    n_train_repeats: int = 6
    n_test_repeats: int = 3
    retention_trials: int = 4
    neutral_stimulus: str = "rest"
    seed: int = 0


def _pattern(obs: Dict[str, Any]) -> np.ndarray:
    """Population response pattern used for retrieval scoring (internal/analysis only)."""
    rates = np.asarray(obs.get("mean_firing_rate_hz", []), dtype=np.float32).ravel()
    if rates.size == 0:
        counts = np.asarray(obs.get("spike_counts", []), dtype=np.float32).ravel()
        dur = max(float(obs.get("duration_ms", 1000)) / 1000.0, 1e-9)
        rates = counts / dur
    return rates.astype(np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel(); b = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _mean_pattern(patterns: List[np.ndarray]) -> np.ndarray:
    if not patterns:
        return np.zeros((0,), dtype=np.float32)
    m = min(len(p) for p in patterns)
    arr = np.stack([p[:m] for p in patterns], axis=0)
    return np.mean(arr, axis=0).astype(np.float32)


class AssociativeMemoryExperiment:
    def __init__(self, network_config: NetworkConfig, config: Optional[AssociativeMemoryConfig] = None):
        self.network_config = network_config
        self.config = config or AssociativeMemoryConfig()

    def _run_obs(self, sim: Simulator, stimulus: str, trial_id: str, seed: int) -> Dict[str, Any]:
        trial = sim.run_trial(stimulus=stimulus, trial_id=trial_id, trial_seed=seed)
        obs = export_observation(trial, modality="extracellular_sim")
        obs["_internal_label"] = stimulus  # internal to experiment, never given to decoder
        return obs

    def _collect_patterns(self, sim: Simulator, stimuli: List[str], repeats: int, seed_base: int, prefix: str) -> Dict[str, List[np.ndarray]]:
        out: Dict[str, List[np.ndarray]] = {s: [] for s in stimuli}
        k = 0
        for r in range(repeats):
            for s in stimuli:
                obs = self._run_obs(sim, s, f"{prefix}_{r}_{k}", seed_base + k)
                out[s].append(_pattern(obs))
                k += 1
        return out

    def run(self, stimuli: List[str]) -> Dict[str, Any]:
        """Run baseline -> learning -> retention -> retrieval protocol.

        Returns machine-readable metrics. No labels are exposed to decoders here;
        this is an evaluation harness measuring network dynamics/synaptic memory.
        """
        if len(stimuli) < 2:
            raise ValueError("need at least 2 stimuli")
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)

        # --- Baseline (plasticity off) ---
        base_cfg = self._copy_config(self.network_config)
        base_cfg.plasticity = PlasticityConfig(enabled=False)
        sim_base = Simulator(base_cfg)
        baseline_patterns = self._collect_patterns(sim_base, stimuli, cfg.n_test_repeats, cfg.seed + 1000, "baseline")
        baseline_means = {s: _mean_pattern(v) for s, v in baseline_patterns.items()}
        baseline_weights = sim_base.get_synaptic_weights()

        # --- Learning (plasticity on) ---
        learn_cfg = self._copy_config(self.network_config)
        # ensure plasticity is enabled for learning phase
        if not learn_cfg.plasticity.enabled:
            learn_cfg.plasticity = PlasticityConfig(enabled=True, stdp_enabled=True,
                                                    a_plus=self.network_config.plasticity.a_plus,
                                                    a_minus=self.network_config.plasticity.a_minus,
                                                    tau_plus_ms=self.network_config.plasticity.tau_plus_ms,
                                                    tau_minus_ms=self.network_config.plasticity.tau_minus_ms)
        else:
            learn_cfg.plasticity = self.network_config.plasticity
        sim_learn = Simulator(learn_cfg)
        pre_learn_weights = sim_learn.get_synaptic_weights().copy()

        # training presentations
        for r in range(cfg.n_train_repeats):
            order = list(stimuli)
            rng.shuffle(order)
            for i, s in enumerate(order):
                sim_learn.run_trial(stimulus=s, trial_id=f"learn_{r}_{i}", trial_seed=cfg.seed + 5000 + r * 100 + i)
        post_learn_weights = sim_learn.get_synaptic_weights().copy()

        # --- Retention interval (neutral stimuli, plasticity off to isolate retention) ---
        sim_learn.config.plasticity = PlasticityConfig(enabled=False)
        for i in range(cfg.retention_trials):
            sim_learn.run_trial(stimulus=cfg.neutral_stimulus, trial_id=f"retention_{i}", trial_seed=cfg.seed + 8000 + i)
        post_retention_weights = sim_learn.get_synaptic_weights().copy()

        # --- Retrieval (plasticity off) ---
        retrieval_patterns = self._collect_patterns(sim_learn, stimuli, cfg.n_test_repeats, cfg.seed + 9000, "retrieval")
        retrieval_means = {s: _mean_pattern(v) for s, v in retrieval_patterns.items()}

        # --- Control: same training count but plasticity off (no synaptic learning) ---
        ctrl_cfg = self._copy_config(self.network_config)
        ctrl_cfg.plasticity = PlasticityConfig(enabled=False)
        sim_ctrl = Simulator(ctrl_cfg)
        rng_ctrl = np.random.default_rng(cfg.seed)  # same shuffle sequence as learning
        for r in range(cfg.n_train_repeats):
            order = list(stimuli)
            rng_ctrl.shuffle(order)
            for i, s in enumerate(order):
                sim_ctrl.run_trial(stimulus=s, trial_id=f"ctrl_{r}_{i}", trial_seed=cfg.seed + 5000 + r * 100 + i)
        for i in range(cfg.retention_trials):
            sim_ctrl.run_trial(stimulus=cfg.neutral_stimulus, trial_id=f"ctrl_ret_{i}", trial_seed=cfg.seed + 8000 + i)
        control_patterns = self._collect_patterns(sim_ctrl, stimuli, cfg.n_test_repeats, cfg.seed + 9000, "ctrl_retrieval")
        control_means = {s: _mean_pattern(v) for s, v in control_patterns.items()}

        # --- Metrics ---
        def retrieval_score(means: Dict[str, np.ndarray], probe_patterns: Dict[str, List[np.ndarray]]) -> Dict[str, Any]:
            # for each probe stimulus, is it most similar to its own learned template?
            correct = 0; total = 0
            margins = []
            per_stim = {}
            for s in stimuli:
                probes = probe_patterns.get(s, [])
                stim_correct = 0
                stim_margins = []
                for p in probes:
                    sims = {t: _cosine(p, means[t]) for t in stimuli}
                    pred = max(sims, key=sims.get)
                    ok = pred == s
                    correct += int(ok); total += 1; stim_correct += int(ok)
                    sorted_sims = sorted(sims.values(), reverse=True)
                    margin = sorted_sims[0] - (sorted_sims[1] if len(sorted_sims) > 1 else 0.0)
                    margins.append(margin); stim_margins.append(margin)
                per_stim[s] = {
                    "accuracy": (stim_correct / len(probes)) if probes else None,
                    "mean_margin": float(np.mean(stim_margins)) if stim_margins else None,
                }
            return {
                "accuracy": (correct / total) if total else None,
                "mean_margin": float(np.mean(margins)) if margins else None,
                "n_total": total,
                "per_stimulus": per_stim,
            }

        baseline_self = retrieval_score(baseline_means, baseline_patterns)
        # learned retrieval: compare retrieval probes to post-learning templates? we use retrieval_means as templates
        learned_self = retrieval_score(retrieval_means, retrieval_patterns)
        # cross: can baseline templates retrieve learned responses? (sanity)
        control_self = retrieval_score(control_means, control_patterns)
        # key: learned probe against learned template vs control probe against control template
        # also compare retrieval probes to baseline templates
        retrieval_vs_baseline_templates = retrieval_score(baseline_means, retrieval_patterns)

        weight_change = post_learn_weights - pre_learn_weights
        weight_l2 = float(np.linalg.norm(weight_change))
        weight_mean_abs = float(np.mean(np.abs(weight_change)))
        weight_max_abs = float(np.max(np.abs(weight_change))) if weight_change.size else 0.0
        retention_weight_drift = float(np.linalg.norm(post_retention_weights - post_learn_weights))

        return {
            "status": "ok",
            "config": asdict(cfg),
            "network": {
                "n_excitatory": self.network_config.n_excitatory,
                "n_inhibitory": self.network_config.n_inhibitory,
                "duration_ms": self.network_config.duration_ms,
                "dt_ms": self.network_config.dt_ms,
                "model": self.network_config.model,
            },
            "stimuli": list(stimuli),
            "n_stimuli": len(stimuli),
            "baseline_retrieval": baseline_self,
            "learned_retrieval": learned_self,
            "control_no_plasticity_retrieval": control_self,
            "retrieval_vs_baseline_templates": retrieval_vs_baseline_templates,
            "weights": {
                "pre_learn_mean": float(np.mean(pre_learn_weights)),
                "post_learn_mean": float(np.mean(post_learn_weights)),
                "post_retention_mean": float(np.mean(post_retention_weights)),
                "change_l2": weight_l2,
                "change_mean_abs": weight_mean_abs,
                "change_max_abs": weight_max_abs,
                "retention_drift_l2": retention_weight_drift,
                "n_synapses": int(len(pre_learn_weights)),
            },
            "interpretation_notes": [
                "Memory is measured as stimulus-specific population pattern retrieval after STDP learning and a retention interval.",
                "Control uses identical protocol but plasticity disabled.",
                "This is a synthetic spiking-network computational result, not a biological memory claim.",
            ],
        }

    def _copy_config(self, cfg: NetworkConfig) -> NetworkConfig:
        # manual deep-ish copy to preserve dataclass types
        return NetworkConfig(
            n_excitatory=cfg.n_excitatory,
            n_inhibitory=cfg.n_inhibitory,
            dt_ms=cfg.dt_ms,
            duration_ms=cfg.duration_ms,
            seed=cfg.seed,
            model=cfg.model,
            lif=cfg.lif,
            alif=cfg.alif,
            synapse=cfg.synapse,
            stimulus=cfg.stimulus,
            plasticity=PlasticityConfig(**asdict(cfg.plasticity)),
            noise_std_mv=cfg.noise_std_mv,
            initial_v_jitter_mv=cfg.initial_v_jitter_mv,
        )
