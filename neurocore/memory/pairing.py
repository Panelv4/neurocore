"""Within-trial associative pairing experiment (STDP-dependent).

Rationale
---------
The simulator's trace-based STDP operates within a trial (traces reset per run_trial).
Therefore a valid associative protocol must create temporal pairing inside one trial.
The LinguisticEncoder emits character pulses sequentially, so a compound stimulus
"cue+target" produces early cue-driven activity followed by late target-driven activity.
STDP should strengthen cue->target synapses. Retrieval is tested by presenting cue only
and measuring whether late-window/target-pattern activity is more similar to the target
than in a no-plasticity control.

Synthetic computational experiment only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List
import numpy as np

from neurocore.simulator.engine import Simulator, NetworkConfig, PlasticityConfig
from neurocore.observation_gateway.gateway import export_observation


@dataclass
class PairingConfig:
    n_train_repeats: int = 12
    n_test_repeats: int = 4
    retention_trials: int = 4
    neutral_stimulus: str = "rest"
    seed: int = 0
    # window for "target-like" response (ms from trial start)
    target_window_ms: tuple = (150, 300)


def _rates_in_window(obs: Dict[str, Any], t0_ms: float, t1_ms: float) -> np.ndarray:
    """Per-neuron firing rate in [t0,t1) ms."""
    n = int(obs.get("n_neurons", 0))
    duration = float(obs.get("duration_ms", 0))
    t0 = max(0.0, float(t0_ms)); t1 = min(duration, float(t1_ms))
    window_s = max((t1 - t0) / 1000.0, 1e-9)
    rates = np.zeros(n, dtype=np.float32)
    spike_times = obs.get("spike_times_ms", [])
    if isinstance(spike_times, list):
        for i, times in enumerate(spike_times[:n]):
            t = np.asarray(times, dtype=np.float32).ravel()
            if t.size:
                rates[i] = float(np.sum((t >= t0) & (t < t1))) / window_s
    return rates


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a=np.asarray(a,dtype=np.float32).ravel(); b=np.asarray(b,dtype=np.float32).ravel()
    na=float(np.linalg.norm(a)); nb=float(np.linalg.norm(b))
    if na<1e-9 or nb<1e-9: return 0.0
    return float(np.dot(a,b)/(na*nb))


def _copy_config(cfg: NetworkConfig) -> NetworkConfig:
    return NetworkConfig(
        n_excitatory=cfg.n_excitatory, n_inhibitory=cfg.n_inhibitory,
        dt_ms=cfg.dt_ms, duration_ms=cfg.duration_ms, seed=cfg.seed, model=cfg.model,
        lif=cfg.lif, alif=cfg.alif, synapse=cfg.synapse, stimulus=cfg.stimulus,
        plasticity=PlasticityConfig(**asdict(cfg.plasticity)),
        noise_std_mv=cfg.noise_std_mv, initial_v_jitter_mv=cfg.initial_v_jitter_mv,
    )


def run_pairing_experiment(network_config: NetworkConfig, cue: str, target: str, cfg: PairingConfig) -> Dict[str, Any]:
    """Train on compound cue+target, probe with cue only; compare STDP on vs off."""
    compound = cue + target
    t0, t1 = cfg.target_window_ms

    # Reference templates from a fresh no-plasticity simulator (same network config seed)
    ref_cfg = _copy_config(network_config)
    ref_cfg.plasticity = PlasticityConfig(enabled=False)
    ref_sim = Simulator(ref_cfg)
    target_templates=[]; compound_templates=[]; cue_templates=[]
    for r in range(cfg.n_test_repeats):
        obs_t = export_observation(ref_sim.run_trial(target, f"ref_t_{r}", trial_seed=cfg.seed + 9000 + r), 'extracellular_sim')
        obs_c = export_observation(ref_sim.run_trial(compound, f"ref_c_{r}", trial_seed=cfg.seed + 9100 + r), 'extracellular_sim')
        obs_cue = export_observation(ref_sim.run_trial(cue, f"ref_cue_{r}", trial_seed=cfg.seed + 9200 + r), 'extracellular_sim')
        target_templates.append(_rates_in_window(obs_t, t0, t1))
        compound_templates.append(_rates_in_window(obs_c, t0, t1))
        cue_templates.append(_rates_in_window(obs_cue, t0, t1))
    target_tpl = np.mean(np.stack(target_templates), axis=0)
    compound_tpl = np.mean(np.stack(compound_templates), axis=0)
    cue_tpl = np.mean(np.stack(cue_templates), axis=0)

    def run_condition(plasticity_on: bool, seed_offset: int) -> Dict[str, Any]:
        nc = _copy_config(network_config)
        nc.plasticity = PlasticityConfig(**{**asdict(network_config.plasticity), 'enabled': plasticity_on})
        if plasticity_on and not nc.plasticity.stdp_enabled:
            nc.plasticity.stdp_enabled = True
        sim = Simulator(nc)
        w_before = sim.get_synaptic_weights().copy()

        # training: compound stimulus (cue then target within same trial)
        for r in range(cfg.n_train_repeats):
            sim.run_trial(stimulus=compound, trial_id=f"train_{r}", trial_seed=cfg.seed + 100 + r)

        w_after_learn = sim.get_synaptic_weights().copy()

        # retention (plasticity off)
        sim.config.plasticity = PlasticityConfig(enabled=False)
        for i in range(cfg.retention_trials):
            sim.run_trial(stimulus=cfg.neutral_stimulus, trial_id=f"ret_{i}", trial_seed=cfg.seed + 1000 + i)
        w_after_retention = sim.get_synaptic_weights().copy()

        # probe: cue only, measure late-window response similarity to reference templates
        probe_target_sims = []
        probe_compound_sims = []
        probe_cue_sims = []
        probe_total_rates = []
        for r in range(cfg.n_test_repeats):
            # same probe seeds across conditions for fairness
            obs_p = export_observation(sim.run_trial(cue, f"probe_{r}", trial_seed=cfg.seed + 3000 + r), 'extracellular_sim')
            late = _rates_in_window(obs_p, t0, t1)
            probe_target_sims.append(_cos(late, target_tpl))
            probe_compound_sims.append(_cos(late, compound_tpl))
            probe_cue_sims.append(_cos(late, cue_tpl))
            probe_total_rates.append(float(np.mean(late)))

        return {
            'plasticity_on': plasticity_on,
            'probe_late_to_target_cosine_mean': float(np.mean(probe_target_sims)),
            'probe_late_to_target_cosine_std': float(np.std(probe_target_sims)),
            'probe_late_to_compound_cosine_mean': float(np.mean(probe_compound_sims)),
            'probe_late_to_cue_cosine_mean': float(np.mean(probe_cue_sims)),
            'probe_late_mean_rate_hz': float(np.mean(probe_total_rates)),
            'weight_change_l2': float(np.linalg.norm(w_after_learn - w_before)),
            'weight_change_mean_abs': float(np.mean(np.abs(w_after_learn - w_before))),
            'retention_drift_l2': float(np.linalg.norm(w_after_retention - w_after_learn)),
            'n_synapses': int(len(w_before)),
        }

    off = run_condition(False, 0)
    on = run_condition(True, 10000)
    return {
        'status': 'ok',
        'config': asdict(cfg),
        'cue': cue, 'target': target, 'compound': compound,
        'network': {'n_excitatory': network_config.n_excitatory, 'n_inhibitory': network_config.n_inhibitory,
                    'duration_ms': network_config.duration_ms, 'dt_ms': network_config.dt_ms, 'model': network_config.model},
        'no_plasticity': off,
        'stdp': on,
        'delta_probe_to_target_cosine': float(on['probe_late_to_target_cosine_mean'] - off['probe_late_to_target_cosine_mean']),
        'delta_probe_to_compound_cosine': float(on['probe_late_to_compound_cosine_mean'] - off['probe_late_to_compound_cosine_mean']),
        'interpretation_notes': [
            'Within-trial pairing: compound stimulus presents cue chars then target chars sequentially.',
            'STDP is trace-based within trial (traces reset per trial), so this pairing is within-trial only.',
            'Positive delta means cue-only probe produced more target-like late activity after STDP learning than without plasticity.',
            'Synthetic computational result; not biological memory.'
        ]
    }
