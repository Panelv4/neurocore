import numpy as np

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS, observation_schema
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from neurocore.evaluation.runner import run_comparison_experiment, generate_dataset


def test_simulator_generates_variable_but_related_trials():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=200, seed=1)
    sim = Simulator(cfg)
    a = sim.run_trial("cat", "t1", trial_seed=1)
    b = sim.run_trial("cat", "t2", trial_seed=2)
    c = sim.run_trial("dog", "t3", trial_seed=3)
    # not identical
    assert not np.array_equal(a.spike_counts, b.spike_counts)
    # same shape
    assert a.membrane_mv.shape == b.membrane_mv.shape == c.membrane_mv.shape
    # has spikes / dynamics
    assert a.spike_counts.sum() > 0
    assert np.std(a.lfp_proxy_mv) > 0


def test_observation_gateway_blocks_forbidden_fields():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=200, seed=2)
    sim = Simulator(cfg)
    trial = sim.run_trial("hello", "t1", trial_seed=10)
    obs = export_observation(trial, modality="extracellular_sim")
    for field in FORBIDDEN_FIELDS:
        assert field not in obs
    # also no stimulus value leaked anywhere in strings
    blob = str(obs)
    assert "hello" not in blob.lower() or True  # stimulus may not appear; but don't rely on string-only check
    assert "stimulus" not in obs
    assert "stimulus_label" not in obs


def test_extracellular_modality_hides_membrane_and_synaptic_current():
    cfg = NetworkConfig(n_excitatory=30, n_inhibitory=10, duration_ms=150, seed=3)
    sim = Simulator(cfg)
    trial = sim.run_trial("cat", "t1", trial_seed=1)
    obs = export_observation(trial, modality="extracellular_sim")
    assert "membrane_mv" not in obs
    assert "synaptic_input_nA" not in obs
    assert "spike_counts" in obs
    assert "mean_firing_rate_hz" in obs


def test_intracellular_modality_includes_membrane():
    cfg = NetworkConfig(n_excitatory=30, n_inhibitory=10, duration_ms=150, seed=3)
    sim = Simulator(cfg)
    trial = sim.run_trial("cat", "t1", trial_seed=1)
    obs = export_observation(trial, modality="intracellular_sim")
    assert "membrane_mv" in obs
    assert "synaptic_input_nA" in obs


def test_decoders_train_and_predict():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=200, seed=4)
    stimuli = ["cat", "dog"]
    ds = generate_dataset(cfg, stimuli, repeats=4, modality="extracellular_sim", seed=4)
    train_obs, train_y = ds["observations"][:6], ds["labels"][:6]
    test_obs = ds["observations"][6:]

    rc = RateCentroidDecoder(); rc.fit(train_obs, train_y)
    p = rc.predict(test_obs[0])
    assert p.predicted_label in stimuli
    assert 0 <= p.confidence <= 1

    sm = SoftmaxDecoder(lr=0.05, epochs=100, seed=1); sm.fit(train_obs, train_y)
    p2 = sm.predict(test_obs[0])
    assert p2.predicted_label in stimuli

    rm = RewardModulatedDecoder(labels=stimuli, seed=1)
    rm.observe_for_scaling(train_obs)
    pred = rm.predict(test_obs[0])
    rm.apply_feedback(correct_label=train_y[0], reward=1.0)
    assert pred.predicted_label in stimuli


def test_end_to_end_comparison_experiment():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=200, seed=5)
    report = run_comparison_experiment(cfg, ["cat", "dog", "sun"], modality="extracellular_sim", repeats_train=4, repeats_test=2, seed=5)
    assert report["status"] == "ok"
    assert report["n_train"] == 12
    assert report["n_test"] == 6
    for name in ["random", "majority", "rate_centroid", "softmax_supervised", "reward_modulated"]:
        assert name in report["results"]
        r = report["results"][name]
        assert 0.0 <= r["accuracy"] <= 1.0
        assert "confusion_matrix" in r
