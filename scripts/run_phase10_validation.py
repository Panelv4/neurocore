from __future__ import annotations
import json, time, math, hashlib, platform, sys, os
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import NetworkConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation
from neurocore.evaluation.runner import generate_dataset, evaluate_decoder, _make_held_out_config
from neurocore.evaluation.metrics import classification_metrics_with_ci, bootstrap_confidence_interval
from neurocore.evaluation.ablations import run_ablation_study, filter_observations
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder, TemporalConvDecoder, TemporalRNNDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from neurocore.decoder.classical import MLPDecoder, ReservoirDecoder

ART = ROOT / 'artifacts' / 'large_scale_validation'
ART.mkdir(parents=True, exist_ok=True)

def jdump(name, obj):
    (ART / name).write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)), encoding='utf-8')
    print('wrote', name)

def make_config(seed, n_exc=80, n_inh=20, duration_ms=300, noise=0.8):
    return NetworkConfig(n_excitatory=n_exc, n_inhibitory=n_inh, duration_ms=duration_ms, dt_ms=1.0, seed=seed, model='lif', noise_std_mv=noise)

def make_decoder_set(stimuli, seed):
    return [
        ('random', lambda: RandomDecoder(labels=stimuli, seed=seed)),
        ('majority', lambda: MajorityDecoder(labels=stimuli)),
        ('rate_centroid', lambda: RateCentroidDecoder()),
        ('softmax', lambda: SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed)),
        ('mlp', lambda: MLPDecoder(hidden_size=32, lr=0.01, epochs=400, l2=0.001, seed=seed)),
        ('temporal_conv', lambda: TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=250, l2=0.001, seed=seed, max_steps=64, feature_mode='combined')),
        ('temporal_rnn', lambda: TemporalRNNDecoder(hidden_size=16, lr=0.01, epochs=250, l2=0.001, seed=seed, max_steps=64, feature_mode='combined')),
        ('reservoir', lambda: ReservoirDecoder(reservoir_size=64, lr=0.05, epochs=300, l2=0.01, seed=seed, max_steps=64, feature_mode='combined')),
    ]

def evaluate_models(train_obs, train_y, test_obs, test_y, stimuli, seed, n_boot=200):
    results = {}
    for name, make in make_decoder_set(stimuli, seed):
        dec = make()
        dec.fit(train_obs, train_y)
        m = evaluate_decoder(dec, test_obs, test_y, stimuli, with_ci=True, n_boot=n_boot, seed=seed)
        m.pop('predictions', None)
        results[name] = m
    # reward modulated separately (online)
    rm = RewardModulatedDecoder(labels=stimuli, lr=0.01, seed=seed)
    rm.observe_for_scaling(train_obs)
    for obs,label in zip(train_obs, train_y):
        pred = rm.predict(obs)
        rm.apply_feedback(correct_label=label, reward=1.0 if pred.predicted_label==label else -1.0)
    m = evaluate_decoder(rm, test_obs, test_y, stimuli, with_ci=True, n_boot=n_boot, seed=seed)
    m.pop('predictions', None)
    results['reward_modulated'] = m
    return results

def benchmark():
    cfg = make_config(1)
    sim = Simulator(cfg)
    sim.run_trial('cat','t0',trial_seed=0)
    n=50
    t0=time.time()
    for i in range(n):
        sim.run_trial('cat', f't{i}', trial_seed=i)
    dt=time.time()-t0
    return {
        'ms_per_trial': round(dt/n*1000,3),
        'trials_per_second': round(n/dt,2),
        'config': cfg.to_dict(),
        'n_trials_measured': n,
        'estimated_10k_trials_minutes': round(10000*dt/n/60,2),
        'estimated_100k_trials_hours': round(100000*dt/n/3600,2),
        'platform': platform.platform(),
        'python': sys.version,
    }

def run_within_topology(stimuli, n_topologies, trials_per_stim_per_topology, seed=42):
    # split per topology: 60/20/20 by trial index per stim
    rows = []
    all_results = []
    for topo_i in range(n_topologies):
        topo_seed = seed + topo_i * 1000
        cfg = make_config(topo_seed)
        train_obs,train_y,test_obs,test_y,val_obs,val_y = [],[],[],[],[],[]
        for si, stim in enumerate(stimuli):
            for rep in range(trials_per_stim_per_topology):
                trial_seed = topo_seed + si*10000 + rep
                trial = Simulator(cfg).run_trial(stim, f't{topo_i}_{si}_{rep}', trial_seed=trial_seed)
                obs = export_observation(trial, 'extracellular_sim')
                obs['trial_id'] = f'topo{topo_i}_t{si}_{rep}'
                r = rep % 5  # 0-2 train, 3 val, 4 test
                if r in (0,1,2):
                    train_obs.append(obs); train_y.append(stim)
                elif r == 3:
                    val_obs.append(obs); val_y.append(stim)
                else:
                    test_obs.append(obs); test_y.append(stim)
        res = evaluate_models(train_obs,train_y,test_obs,test_y,stimuli,seed=topo_seed,n_boot=200)
        all_results.append({'topology_index': topo_i, 'topology_seed': topo_seed, 'n_train':len(train_y),'n_val':len(val_y),'n_test':len(test_y), 'results':res})
        print(f'within-topology {topo_i+1}/{n_topologies} done')
    # aggregate
    summary = {}
    model_names = list(all_results[0]['results'].keys())
    for m in model_names:
        accs = [r['results'][m]['accuracy'] for r in all_results]
        summary[m] = {'mean_accuracy': float(np.mean(accs)), 'std_accuracy': float(np.std(accs)), 'min': float(np.min(accs)), 'max': float(np.max(accs)), 'n_topologies': len(accs)}
    return {'per_topology': all_results, 'summary': summary, 'n_topologies': n_topologies, 'stimuli': stimuli, 'trials_per_stim_per_topology': trials_per_stim_per_topology}

def run_held_out_topology(stimuli, n_topologies, trials_per_stim_per_topology, seed=42, train_frac=0.6, val_frac=0.2):
    # generate per-topology datasets then split topologies
    topo_data = []
    for topo_i in range(n_topologies):
        topo_seed = seed + topo_i * 1000
        cfg = make_config(topo_seed)
        obs_list, y_list = [], []
        sim = Simulator(cfg)
        for si, stim in enumerate(stimuli):
            for rep in range(trials_per_stim_per_topology):
                trial_seed = topo_seed + si*10000 + rep
                trial = sim.run_trial(stim, f't{topo_i}_{si}_{rep}', trial_seed=trial_seed)
                obs = export_observation(trial, 'extracellular_sim')
                obs['trial_id'] = f'topo{topo_i}_t{si}_{rep}'
                obs_list.append(obs); y_list.append(stim)
        topo_data.append({'topology_index': topo_i, 'topology_seed': topo_seed, 'observations': obs_list, 'labels': y_list})
        print(f'held-out-topology generated topo {topo_i+1}/{n_topologies}')
    n_train = max(1, int(n_topologies*train_frac))
    n_val = max(1, int(n_topologies*val_frac))
    train_topos = topo_data[:n_train]
    val_topos = topo_data[n_train:n_train+n_val]
    test_topos = topo_data[n_train+n_val:]
    if not test_topos:
        test_topos = val_topos[-1:]
        val_topos = val_topos[:-1]
    def merge(topos):
        o,y=[],[]
        for t in topos: o.extend(t['observations']); y.extend(t['labels'])
        return o,y
    train_obs,train_y = merge(train_topos)
    val_obs,val_y = merge(val_topos)
    test_obs,test_y = merge(test_topos)
    res = evaluate_models(train_obs,train_y,test_obs,test_y,stimuli,seed=seed,n_boot=300)
    return {
        'split': {'train_topologies':[t['topology_index'] for t in train_topos], 'val_topologies':[t['topology_index'] for t in val_topos], 'test_topologies':[t['topology_index'] for t in test_topos]},
        'n_train':len(train_y),'n_val':len(val_y),'n_test':len(test_y),
        'results': res,
        'stimuli': stimuli,
        'n_topologies': n_topologies,
        'trials_per_stim_per_topology': trials_per_stim_per_topology,
    }

def run_shuffled_label_control(stimuli, n_repetitions=100, seed=42):
    # small scale but many repetitions
    cfg = make_config(seed)
    train_ds = generate_dataset(cfg, stimuli, repeats=10, modality='extracellular_sim', seed=seed)
    test_ds = generate_dataset(cfg, stimuli, repeats=5, modality='extracellular_sim', seed=seed+10000)
    rng = np.random.default_rng(seed)
    accs = []
    for i in range(n_repetitions):
        shuffled = list(train_ds['labels'])
        local_rng = np.random.default_rng(seed + i)
        local_rng.shuffle(shuffled)
        dec = SoftmaxDecoder(lr=0.05, epochs=200, l2=0.01, seed=seed+i)
        dec.fit(train_ds['observations'], shuffled)
        preds = [dec.predict(o).predicted_label for o in test_ds['observations']]
        accs.append(sum(a==b for a,b in zip(preds,test_ds['labels']))/len(test_ds['labels']))
    accs = np.array(accs)
    chance = 1.0/len(stimuli)
    return {
        'n_repetitions': n_repetitions,
        'n_train': len(train_ds['labels']),
        'n_test': len(test_ds['labels']),
        'stimuli': stimuli,
        'chance': chance,
        'mean_accuracy': float(np.mean(accs)),
        'std_accuracy': float(np.std(accs)),
        'min': float(np.min(accs)),
        'max': float(np.max(accs)),
        'p95': float(np.quantile(accs,0.95)),
        'fraction_above_chance_plus_0.1': float(np.mean(accs > chance + 0.1)),
        'accuracies': [float(x) for x in accs],
    }

def main():
    started = time.time()
    stimuli_10 = ['cat','dog','sun','car','tree','book','fish','bird','hand','rain']
    stimuli_20 = stimuli_10 + ['moon','star','ship','ball','door','milk','shoe','frog','king','leaf']

    bench = benchmark()
    jdump('COMPUTE_BENCHMARK.json', bench)
    print('benchmark:', bench)

    # Stage 2 medium: 10 stimuli, 8 topologies, 25 trials/stim/topology = 2000 trials
    print('\n== Stage 2: within-topology (10 stimuli, 8 topologies, 25 trials/stim/topo) ==')
    within = run_within_topology(stimuli_10, n_topologies=8, trials_per_stim_per_topology=25, seed=42)
    jdump('WITHIN_TOPOLOGY_RESULTS.json', within)

    print('\n== Stage 3: held-out-topology (10 stimuli, 8 topologies, 25 trials/stim/topo) ==')
    heldout = run_held_out_topology(stimuli_10, n_topologies=8, trials_per_stim_per_topology=25, seed=42)
    jdump('HELD_OUT_TOPOLOGY_RESULTS.json', heldout)

    print('\n== Negative control: 100 shuffled-label repetitions ==')
    neg = run_shuffled_label_control(stimuli_10, n_repetitions=100, seed=42)
    jdump('NEGATIVE_CONTROL_RESULTS.json', neg)

    print('\n== Ablation (extracellular_sim, 10 stimuli) ==')
    ab_cfg = make_config(42)
    ab = run_ablation_study(ab_cfg, stimuli_10, modality='extracellular_sim', repeats_train=10, repeats_test=5, seed=42, evaluation_mode='within_config', n_boot=200)
    jdump('ABLATION_RESULTS.json', ab)

    # Stage 4: larger scale 20 stimuli, 10 topologies, 25 trials/stim/topo = 5000 trials
    print('\n== Stage 4: larger held-out-topology (20 stimuli, 10 topologies, 25 trials/stim/topo) ==')
    heldout20 = run_held_out_topology(stimuli_20, n_topologies=10, trials_per_stim_per_topology=25, seed=99)
    jdump('HELD_OUT_TOPOLOGY_20STIM_RESULTS.json', heldout20)

    summary = {
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.time()-started,2),
        'actual_scale': {
            'stage2_within_topology': {'stimuli':10,'topologies':8,'trials_per_stim_per_topology':25,'total_trials':10*8*25},
            'stage3_heldout_topology': {'stimuli':10,'topologies':8,'trials_per_stim_per_topology':25,'total_trials':10*8*25},
            'stage4_heldout_topology_20stim': {'stimuli':20,'topologies':10,'trials_per_stim_per_topology':25,'total_trials':20*10*25},
            'negative_control_repetitions': 100,
        },
        'benchmark': bench,
        'within_topology_summary': within['summary'],
        'heldout_topology_summary': {k:{'accuracy':v['accuracy'], 'ci95':v.get('confidence_intervals',{}).get('accuracy')} for k,v in heldout['results'].items()},
        'heldout20_summary': {k:{'accuracy':v['accuracy'], 'ci95':v.get('confidence_intervals',{}).get('accuracy')} for k,v in heldout20['results'].items()},
        'negative_control': {k:v for k,v in neg.items() if k!='accuracies'},
        'ablation_modalities': list(ab['ablation_results'].keys()),
    }
    jdump('RESULTS_SUMMARY.json', summary)
    print('\nDONE in', summary['elapsed_seconds'], 's')

if __name__ == '__main__':
    main()
