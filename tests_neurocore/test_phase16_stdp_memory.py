import numpy as np

from neurocore.simulator.engine import NetworkConfig, PlasticityConfig, StimulusConfig, Simulator
from neurocore.learning.stdp import STDPConfig, stdp_pair_delta
from neurocore.memory.associative import AssociativeMemoryExperiment, AssociativeMemoryConfig


def test_stdp_pair_rule_sign():
    cfg = STDPConfig(a_plus=0.02, a_minus=0.024, tau_plus_ms=20.0, tau_minus_ms=20.0)
    # pre before post (dt = t_pre - t_post < 0) -> potentiation
    assert stdp_pair_delta(-10.0, cfg) > 0
    # post before pre -> depression
    assert stdp_pair_delta(10.0, cfg) < 0
    # same time -> zero
    assert stdp_pair_delta(0.0, cfg) == 0.0
    # magnitude decays with distance
    assert stdp_pair_delta(-5.0, cfg) > stdp_pair_delta(-30.0, cfg) > 0


def test_plasticity_disabled_preserves_weights():
    cfg = NetworkConfig(
        n_excitatory=30, n_inhibitory=8, duration_ms=200, dt_ms=1.0, seed=7,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0),
        plasticity=PlasticityConfig(enabled=False),
    )
    sim = Simulator(cfg)
    w0 = sim.get_synaptic_weights().copy()
    for i in range(3):
        sim.run_trial('cat', f't{i}', trial_seed=100+i)
    w1 = sim.get_synaptic_weights()
    assert np.array_equal(w0, w1)


def test_stdp_enabled_changes_weights():
    cfg = NetworkConfig(
        n_excitatory=40, n_inhibitory=10, duration_ms=500, dt_ms=1.0, seed=7,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0, pulse_current_nA=30.0, background_rate_hz=8.0),
        plasticity=PlasticityConfig(enabled=True, stdp_enabled=True, a_plus=0.05, a_minus=0.06),
    )
    sim = Simulator(cfg)
    w0 = sim.get_synaptic_weights().copy()
    # run enough trials to produce spikes/updates
    for i in range(5):
        sim.run_trial('cat dog sun fish', f't{i}', trial_seed=200+i)
    w1 = sim.get_synaptic_weights()
    assert not np.array_equal(w0, w1)
    assert np.isfinite(w1).all()
    # weights remain within configured bounds (sign preserved)
    exc_pre = sim.neuron_types[sim.syn_pre] == 0
    assert np.all(w1[exc_pre] >= cfg.plasticity.w_min_exc - 1e-6)
    assert np.all(w1[exc_pre] <= cfg.plasticity.w_max_exc + 1e-6)


def test_stdp_weight_change_directional_for_correlated_input():
    # Two stimuli with different input patterns; repeated presentation should
    # change weights (learning signal exists) and not blow up.
    cfg = NetworkConfig(
        n_excitatory=40, n_inhibitory=10, duration_ms=250, dt_ms=1.0, seed=11,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0),
        plasticity=PlasticityConfig(enabled=True, stdp_enabled=True, a_plus=0.03, a_minus=0.036),
    )
    sim = Simulator(cfg)
    w0 = sim.get_synaptic_weights().copy()
    for i in range(8):
        sim.run_trial('cat', f'cat{i}', trial_seed=10+i)
        sim.run_trial('dog', f'dog{i}', trial_seed=100+i)
    w1 = sim.get_synaptic_weights()
    delta = w1 - w0
    assert float(np.linalg.norm(delta)) > 0.0
    assert float(np.mean(np.abs(delta))) > 0.0


def test_associative_memory_experiment_runs_and_reports():
    cfg = NetworkConfig(
        n_excitatory=40, n_inhibitory=10, duration_ms=250, dt_ms=1.0, seed=21,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0),
        plasticity=PlasticityConfig(enabled=True, stdp_enabled=True, a_plus=0.03, a_minus=0.036),
    )
    exp = AssociativeMemoryExperiment(cfg, AssociativeMemoryConfig(
        n_train_repeats=4, n_test_repeats=2, retention_trials=2, seed=21
    ))
    result = exp.run(['cat', 'dog', 'sun'])
    assert result['status'] == 'ok'
    assert result['n_stimuli'] == 3
    assert result['weights']['n_synapses'] > 0
    # weights should change during learning phase
    assert result['weights']['change_l2'] > 0.0
    assert result['weights']['change_mean_abs'] > 0.0
    # retention should not drift weights (plasticity was off)
    assert result['weights']['retention_drift_l2'] == 0.0
    # retrieval metrics exist
    for key in ['baseline_retrieval', 'learned_retrieval', 'control_no_plasticity_retrieval']:
        assert 0.0 <= result[key]['accuracy'] <= 1.0
        assert result[key]['n_total'] == 6  # 3 stimuli * 2 repeats
    # control with no plasticity should have no weight change by construction
    # (control uses its own simulator; we check learning sim changed)
    assert np.isfinite(result['weights']['post_learn_mean'])


def test_pairing_experiment_runs_and_reports():
    from neurocore.memory.pairing import run_pairing_experiment, PairingConfig
    cfg = NetworkConfig(
        n_excitatory=40, n_inhibitory=10, duration_ms=300, dt_ms=1.0, seed=5,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0, pulse_current_nA=28.0),
        plasticity=PlasticityConfig(enabled=True, stdp_enabled=True, a_plus=0.04, a_minus=0.048),
    )
    pcfg = PairingConfig(n_train_repeats=3, n_test_repeats=2, retention_trials=2, seed=5, target_window_ms=(120,250))
    r = run_pairing_experiment(cfg, cue='cat', target='dog', cfg=pcfg)
    assert r['status'] == 'ok'
    assert r['no_plasticity']['weight_change_l2'] == 0.0
    assert r['stdp']['weight_change_l2'] > 0.0
    assert r['stdp']['retention_drift_l2'] == 0.0
    assert 'delta_probe_to_target_cosine' in r


def test_persistent_state_and_traces_option():
    # reset_state_each_trial=False should carry membrane state across trials
    cfg = NetworkConfig(
        n_excitatory=30, n_inhibitory=8, duration_ms=200, dt_ms=1.0, seed=9,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0, pulse_current_nA=25.0),
        plasticity=PlasticityConfig(enabled=False),
        reset_state_each_trial=False,
    )
    sim = Simulator(cfg)
    # first trial
    sim.run_trial('cat', 't1', trial_seed=1)
    v_after_1 = sim._persistent_v.copy()
    # second trial with same seed would differ if state reset; but with carryover it continues
    sim.run_trial('cat', 't2', trial_seed=1)
    v_after_2 = sim._persistent_v.copy()
    # carried state means the simulator evolved; both should be finite
    assert np.isfinite(v_after_1).all()
    assert np.isfinite(v_after_2).all()
    # reset_state should restore baseline-like state
    sim.reset_state(reseed=9)
    v_reset = sim._persistent_v.copy()
    assert np.isfinite(v_reset).all()

    # persistent traces option should be accepted and run
    cfg2 = NetworkConfig(
        n_excitatory=30, n_inhibitory=8, duration_ms=200, dt_ms=1.0, seed=9,
        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0, pulse_current_nA=30.0, background_rate_hz=8.0),
        plasticity=PlasticityConfig(enabled=True, stdp_enabled=True, a_plus=0.05, a_minus=0.06, persistent_traces=True),
        reset_state_each_trial=True,
    )
    sim2 = Simulator(cfg2)
    w0 = sim2.get_synaptic_weights().copy()
    for i in range(4):
        sim2.run_trial('cat dog', f'x{i}', trial_seed=10+i)
    w1 = sim2.get_synaptic_weights()
    assert not np.array_equal(w0, w1)
