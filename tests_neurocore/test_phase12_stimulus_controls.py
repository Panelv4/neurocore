import numpy as np

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation
from neurocore.decoder.base import extract_observation_features


def test_anagram_stimuli_have_identical_coarse_stats():
    # S2 anagram control: same chars/freq/gain/length, different order
    stims = ['tops','stop','pots','opts','post','spot','ptos','tpos','opst','sotp']
    def coarse(s):
        chars=list(s.lower())
        gains=[0.6 + 0.4*((ord(ch)%10)/10.0) for ch in chars]
        ords=[ord(ch) for ch in chars]
        return (len(chars), round(sum(gains),6), round(float(np.mean(gains)),6), len(set(chars)))
    vals = [coarse(s) for s in stims]
    assert len(set(vals)) == 1


def test_length_matched_stimuli_same_length():
    stims = ['bark','clam','dune','frog','hawk','limp','nest','pond','reef','swim']
    assert len(set(len(s) for s in stims)) == 1


def test_population_invariant_features_permutation_invariant_math():
    rng = np.random.default_rng(0)
    obs = {
        'trial_id':'t1',
        'mean_firing_rate_hz':rng.random(40).tolist(),
        'spike_counts':rng.integers(0,5,size=40).tolist(),
        'excitatory_inhibitory_rate_hz':[1.2,0.8],
        'population_rate_hz':rng.random(20).tolist(),
        'lfp_proxy_mv':rng.normal(0,1,size=20).tolist(),
        'neuron_types': [0]*32 + [1]*8,
        'n_neurons':40,
        'duration_ms':100,
    }
    perm = rng.permutation(40)
    obs_p = dict(obs)
    for k in ['mean_firing_rate_hz','spike_counts','neuron_types']:
        obs_p[k] = np.asarray(obs[k])[perm].tolist()
    f1 = extract_observation_features(obs, feature_set='population_invariant')
    f2 = extract_observation_features(obs_p, feature_set='population_invariant')
    assert np.allclose(f1, f2)
    n1 = extract_observation_features(obs, feature_set='neuron_index')
    n2 = extract_observation_features(obs_p, feature_set='neuron_index')
    assert not np.allclose(n1, n2)


def test_observation_gateway_blocks_forbidden_fields_phase12():
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=80, seed=1,
                        stimulus=StimulusConfig(encoding_mode='topology_randomized', mapping_seed=123))
    sim = Simulator(cfg)
    trial = sim.run_trial('tops', 't1', trial_seed=1)
    obs = export_observation(trial, 'extracellular_sim')
    for field in ['mapping_seed','encoding_mode','stimulus','label','seed','trial_seed','config','connectivity','weights']:
        assert field not in obs


def test_anagram_order_changes_encoder_output():
    # Encoder is position-sensitive by design; different order should produce different pattern
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=80, seed=1,
                        stimulus=StimulusConfig(encoding_mode='topology_randomized', mapping_seed=999))
    sim = Simulator(cfg)
    t1 = sim.run_trial('tops', 't1', trial_seed=1)
    t2 = sim.run_trial('stop', 't2', trial_seed=1)
    # observations will differ because encoder output differs (and same trial seed but different stimulus)
    r1 = t1.population_rate_hz
    r2 = t2.population_rate_hz
    assert not np.allclose(r1, r2)
