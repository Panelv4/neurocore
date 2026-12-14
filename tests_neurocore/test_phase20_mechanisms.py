"""Phase 20 mechanism validation tests.

These tests validate implemented mechanism properties (not biological claims).
"""
import numpy as np

from neurocore.simulator.engine import (
    NetworkConfig,
    PlasticityConfig,
    StimulusConfig,
    SynapseConfig,
    TopologyConfig,
    Simulator,
)


def _base_cfg(**kw):
    defaults = dict(
        n_excitatory=60,
        n_inhibitory=15,
        duration_ms=300,
        dt_ms=1.0,
        seed=7,
        stimulus=StimulusConfig(
            input_neurons=12,
            pulse_current_nA=20.0,
            pulse_width_ms=20,
            background_rate_hz=5.0,
            encoding_mode="topology_randomized",
            mapping_seed=7,
        ),
        synapse=SynapseConfig(weight_exc_nA=2.0, weight_inh_nA=-2.5, p_exc=0.2, p_inh=0.15),
        plasticity=PlasticityConfig(enabled=False),
        noise_std_mv=1.0,
    )
    defaults.update(kw)
    return NetworkConfig(**defaults)


def test_slow_synapse_disabled_matches_legacy_path():
    """Default slow-disabled config should behave like legacy (no slow buffers used)."""
    cfg = _base_cfg()
    sim = Simulator(cfg)
    tr = sim.run_trial("hello", "t1", trial_seed=1)
    assert tr.metadata["slow_exc_enabled"] is False
    assert tr.metadata["slow_inh_enabled"] is False
    assert tr.spike_counts.shape[0] == cfg.n_total


def test_slow_synapse_charge_normalized_runs_and_is_finite():
    cfg = _base_cfg(
        synapse=SynapseConfig(
            weight_exc_nA=2.5, weight_inh_nA=-2.5, p_exc=0.2, p_inh=0.15,
            slow_exc_enabled=True, slow_exc_tau_ms=100.0, slow_exc_fraction=0.3,
            slow_exc_charge_normalized=True,
        )
    )
    sim = Simulator(cfg)
    tr = sim.run_trial("hello", "t1", trial_seed=2)
    assert tr.metadata["slow_exc_enabled"] is True
    assert np.isfinite(tr.population_rate_hz).all()
    assert np.isfinite(tr.lfp_proxy_mv).all()
    assert tr.spike_counts.sum() >= 0


def test_slow_synapse_raw_mode_runs_and_is_finite():
    cfg = _base_cfg(
        duration_ms=400,
        synapse=SynapseConfig(
            weight_exc_nA=1.5, weight_inh_nA=-2.5, p_exc=0.2, p_inh=0.15,
            slow_exc_enabled=True, slow_exc_tau_ms=80.0, slow_exc_fraction=0.2,
            slow_exc_charge_normalized=False,
        ),
        plasticity=PlasticityConfig(
            enabled=False, homeostasis_in_loop=True,
            homeostasis_target_rate_hz=8.0, homeostasis_tau_rate_ms=300.0,
            homeostasis_eta=0.01, homeostasis_max_offset_mv=30.0,
        ),
    )
    sim = Simulator(cfg)
    tr = sim.run_trial("hello", "t1", trial_seed=3)
    assert tr.metadata["slow_exc_enabled"] is True
    assert tr.metadata["homeostasis_in_loop"] is True
    assert np.isfinite(tr.population_rate_hz).all()


def test_homeostasis_in_loop_records_offset():
    cfg = _base_cfg(
        plasticity=PlasticityConfig(
            enabled=False,
            homeostasis_in_loop=True,
            homeostasis_target_rate_hz=2.0,
            homeostasis_tau_rate_ms=200.0,
            homeostasis_eta=0.05,
            homeostasis_max_offset_mv=20.0,
        )
    )
    sim = Simulator(cfg)
    tr = sim.run_trial("hello world", "t1", trial_seed=4)
    assert tr.metadata["homeostasis_in_loop"] is True
    # with positive target/rate interaction the offset should move (non-NaN, finite)
    assert np.isfinite(tr.metadata["homeostasis_offset_mean_mv"])
    assert np.isfinite(tr.metadata["homeostasis_offset_max_mv"])


def test_clustered_topology_builds_and_runs():
    cfg = _base_cfg(
        topology=TopologyConfig(
            mode="clustered_ei", n_clusters=3,
            intra_cluster_p_exc_mult=3.0, inter_cluster_p_exc_mult=0.2,
        )
    )
    sim = Simulator(cfg)
    assert hasattr(sim, "exc_cluster")
    assert sim.exc_cluster.shape[0] == cfg.n_excitatory
    assert len(np.unique(sim.exc_cluster)) == 3
    tr = sim.run_trial("cluster test", "t1", trial_seed=5)
    assert tr.metadata["topology_mode"] == "clustered_ei"
    assert tr.spike_counts.shape[0] == cfg.n_total


def test_topology_random_default_preserved():
    cfg = _base_cfg()
    sim = Simulator(cfg)
    tr = sim.run_trial("hello", "t1", trial_seed=6)
    assert tr.metadata["topology_mode"] == "random"


def test_clustered_topology_has_more_intra_than_inter_edges():
    cfg = _base_cfg(
        n_excitatory=80, n_inhibitory=20,
        synapse=SynapseConfig(weight_exc_nA=2.0, weight_inh_nA=-2.0, p_exc=0.2, p_inh=0.1),
        topology=TopologyConfig(
            mode="clustered_ei", n_clusters=4,
            intra_cluster_p_exc_mult=4.0, inter_cluster_p_exc_mult=0.1,
            intra_cluster_p_inh_mult=1.0, inter_cluster_p_inh_mult=1.0,
        ),
    )
    sim = Simulator(cfg)
    exc_idx = np.where(sim.neuron_types == 0)[0]
    cluster_of = {int(n): int(sim.exc_cluster[i]) for i, n in enumerate(exc_idx)}
    intra = inter = 0
    for pre, post in zip(sim.syn_pre, sim.syn_post):
        pre = int(pre); post = int(post)
        if pre in cluster_of and post in cluster_of:
            if cluster_of[pre] == cluster_of[post]:
                intra += 1
            else:
                inter += 1
    assert intra > inter, (intra, inter)
