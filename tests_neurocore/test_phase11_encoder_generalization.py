import numpy as np

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator, LinguisticEncoder
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.decoder.base import extract_observation_features
from neurocore.decoder.temporal import SoftmaxDecoder
from neurocore.decoder.baselines import RateCentroidDecoder


def test_fixed_global_encoder_is_deterministic():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=80, seed=1,
                        stimulus=StimulusConfig(encoding_mode='fixed_global', mapping_seed=0))
    enc = LinguisticEncoder(20, seed=cfg.seed, mapping_seed=0, encoding_mode='fixed_global')
    a = enc.encode('cat', 80, 1.0, cfg.stimulus)
    b = enc.encode('cat', 80, 1.0, cfg.stimulus)
    assert np.allclose(a, b)


def test_randomized_mapping_differs_across_mapping_seeds():
    stim_cfg_a = StimulusConfig(encoding_mode='run_randomized_shared', mapping_seed=111)
    stim_cfg_b = StimulusConfig(encoding_mode='run_randomized_shared', mapping_seed=222)
    enc_a = LinguisticEncoder(20, seed=1, mapping_seed=111, encoding_mode='run_randomized_shared')
    enc_b = LinguisticEncoder(20, seed=1, mapping_seed=222, encoding_mode='run_randomized_shared')
    a = enc_a.encode('cat', 80, 1.0, stim_cfg_a)
    b = enc_b.encode('cat', 80, 1.0, stim_cfg_b)
    assert not np.allclose(a, b)


def test_fixed_global_has_structural_overlap_across_projection_seeds():
    # same char-index mapping, different projection seed
    enc1 = LinguisticEncoder(20, seed=1, mapping_seed=0, encoding_mode='fixed_global')
    enc2 = LinguisticEncoder(20, seed=999, mapping_seed=0, encoding_mode='fixed_global')
    a = enc1.encode('cat', 80, 1.0, StimulusConfig()).mean(axis=1)
    b = enc2.encode('cat', 80, 1.0, StimulusConfig()).mean(axis=1)
    top_a = set(np.argsort(a)[-5:])
    top_b = set(np.argsort(b)[-5:])
    assert len(top_a & top_b) >= 3  # structural overlap from deterministic char indices


def test_gateway_blocks_mapping_metadata():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=80, seed=1,
                        stimulus=StimulusConfig(encoding_mode='topology_randomized', mapping_seed=123))
    sim = Simulator(cfg)
    trial = sim.run_trial('cat', 't1', trial_seed=1)
    obs = export_observation(trial, 'extracellular_sim')
    for field in ['mapping_seed', 'encoding_mode', 'stimulus', 'label', 'seed', 'trial_seed']:
        assert field not in obs
    assert 'mean_firing_rate_hz' in obs


def test_population_invariant_features_are_permutation_invariant():
    rng = np.random.default_rng(0)
    obs = {
        'trial_id': 't1',
        'mean_firing_rate_hz': rng.random(40).tolist(),
        'spike_counts': rng.integers(0, 5, size=40).tolist(),
        'excitatory_inhibitory_rate_hz': [1.2, 0.8],
        'population_rate_hz': rng.random(20).tolist(),
        'lfp_proxy_mv': rng.normal(0, 1, size=20).tolist(),
        'n_neurons': 40,
        'duration_ms': 100,
    }
    perm = rng.permutation(40)
    obs_perm = dict(obs)
    obs_perm['mean_firing_rate_hz'] = np.asarray(obs['mean_firing_rate_hz'])[perm].tolist()
    obs_perm['spike_counts'] = np.asarray(obs['spike_counts'])[perm].tolist()

    f1 = extract_observation_features(obs, feature_set='population_invariant')
    f2 = extract_observation_features(obs_perm, feature_set='population_invariant')
    assert np.allclose(f1, f2)

    # neuron_index should change when neuron identities are permuted
    n1 = extract_observation_features(obs, feature_set='neuron_index')
    n2 = extract_observation_features(obs_perm, feature_set='neuron_index')
    assert not np.allclose(n1, n2)


def test_decoders_accept_feature_set_arg():
    obs = [{
        'trial_id': f't{i}', 'mean_firing_rate_hz': np.random.RandomState(i).rand(20).tolist(),
        'spike_counts': [1]*20, 'excitatory_inhibitory_rate_hz': [1.0, 0.5],
        'population_rate_hz': [0.1]*10, 'lfp_proxy_mv': [0.0]*10, 'n_neurons': 20, 'duration_ms': 100,
    } for i in range(8)]
    labels = ['a','b','a','b','a','b','a','b']
    dec = SoftmaxDecoder(lr=0.05, epochs=50, l2=0.01, seed=0, feature_mode='combined', feature_set='population_invariant')
    dec.fit(obs, labels)
    pred = dec.predict(obs[0])
    assert pred.predicted_label in {'a','b'}
    rc = RateCentroidDecoder(feature_mode='combined', feature_set='population_invariant')
    rc.fit(obs, labels)
    pred2 = rc.predict(obs[0])
    assert pred2.predicted_label in {'a','b'}
