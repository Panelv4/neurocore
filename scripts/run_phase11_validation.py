from __future__ import annotations
import json, time, platform, sys, hashlib, os, traceback
from pathlib import Path
from dataclasses import asdict
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.evaluation.metrics import classification_metrics_with_ci
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder, TemporalConvDecoder, TemporalRNNDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from neurocore.decoder.classical import MLPDecoder, ReservoirDecoder
from neurocore.decoder.base import extract_observation_features, align_feature_vector

ART = ROOT / 'artifacts' / 'phase11'
ART.mkdir(parents=True, exist_ok=True)

STIMULI_10 = ['cat','dog','sun','car','tree','book','fish','bird','hand','rain']

# --- utilities ---

def jdump(name, obj):
    p = ART / name
    p.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)), encoding='utf-8')
    print(f'wrote {name}', flush=True)

def sha256_json(obj) -> str:
    b = json.dumps(obj, sort_keys=True, separators=(',',':'), default=str).encode('utf-8')
    return hashlib.sha256(b).hexdigest()

def make_cfg(seed, *, encoding_mode='fixed_global', mapping_seed=0, n_exc=80, n_inh=20, duration_ms=300, noise=0.8):
    stim = StimulusConfig(encoding_mode=encoding_mode, mapping_seed=int(mapping_seed))
    return NetworkConfig(n_excitatory=n_exc, n_inhibitory=n_inh, duration_ms=duration_ms, dt_ms=1.0,
                         seed=seed, model='lif', noise_std_mv=noise, stimulus=stim)


def make_decoders(stimuli: List[str], seed: int, feature_set: str) -> List[Tuple[str, Any]]:
    # feature_mode fixed to 'combined' for static decoders; temporal conv uses spike_timing
    return [
        ('random', RandomDecoder(labels=stimuli, seed=seed)),
        ('majority', MajorityDecoder(labels=stimuli)),
        ('rate_centroid', RateCentroidDecoder(feature_mode='combined', feature_set=feature_set)),
        ('softmax', SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed, feature_mode='combined', feature_set=feature_set)),
        ('mlp', MLPDecoder(hidden_size=32, lr=0.01, epochs=400, l2=0.001, seed=seed, feature_mode='combined', feature_set=feature_set)),
        ('temporal_conv', TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=200, l2=0.001, seed=seed, max_steps=64, feature_mode='spike_timing', feature_set=feature_set)),
        ('reservoir', ReservoirDecoder(reservoir_size=64, spectral_scale=0.9, lr=0.05, epochs=300, l2=0.01, seed=seed, max_steps=64, feature_mode='spike_timing', feature_set=feature_set)),
        ('reward_modulated', RewardModulatedDecoder(labels=stimuli, lr=0.01, seed=seed, feature_mode='combined', feature_set=feature_set)),
    ]


def fit_predict(dec, train_obs, train_y, test_obs):
    name = dec.name
    if name == 'reward_modulated_decoder':
        dec.observe_for_scaling(train_obs)
        for obs, label in zip(train_obs, train_y):
            pred = dec.predict(obs)
            dec.apply_feedback(correct_label=label, reward=1.0 if pred.predicted_label == label else -1.0)
    else:
        dec.fit(train_obs, train_y)
    preds=[]; confs=[]; raw=[]
    for obs in test_obs:
        p = dec.predict(obs)
        preds.append(p.predicted_label)
        confs.append(float(p.confidence))
        raw.append({'trial_id': obs.get('trial_id'), 'predicted': p.predicted_label, 'confidence': float(p.confidence)})
    return preds, confs, raw


def balanced_accuracy_from_confusion(confusion: Any, labels: List[str]) -> float:
    recalls = []
    if isinstance(confusion, dict):
        for lab in labels:
            row = confusion.get(lab, {})
            tp = float(row.get(lab, 0))
            total = float(sum(row.values()))
            recalls.append(tp/total if total > 0 else 0.0)
    else:
        # assume list-of-lists in labels order
        mat = np.asarray(confusion, dtype=np.float64)
        for i in range(len(labels)):
            total = float(mat[i].sum()) if i < mat.shape[0] else 0.0
            tp = float(mat[i, i]) if i < mat.shape[0] and i < mat.shape[1] else 0.0
            recalls.append(tp/total if total > 0 else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


def evaluate_decoders(train_obs, train_y, test_obs, test_y, stimuli, seed, feature_set, n_boot=200):
    results={}
    all_raw={}
    for name, dec in make_decoders(stimuli, seed, feature_set):
        preds, confs, raw = fit_predict(dec, train_obs, train_y, test_obs)
        m = classification_metrics_with_ci(test_y, preds, stimuli, n_boot=n_boot, confidence=0.95, seed=seed)
        # remove per-sample predictions from metrics to keep JSON small (we store separately)
        m.pop('predictions', None)
        m['balanced_accuracy'] = balanced_accuracy_from_confusion(m.get('confusion_matrix', {}), stimuli)
        m['mean_confidence'] = float(np.mean(confs)) if confs else None
        m['feature_set'] = feature_set
        m['decoder'] = name
        # attach true labels to raw
        for r, yt in zip(raw, test_y):
            r['true_label'] = yt
            r['correct'] = (r['predicted'] == yt)
        results[name] = m
        all_raw[name] = raw
    return results, all_raw


def generate_topology_dataset(topo_seed: int, stimuli: List[str], trials_per_stim: int, encoding_mode: str, mapping_seed: int, trial_seed_base: int):
    cfg = make_cfg(topo_seed, encoding_mode=encoding_mode, mapping_seed=mapping_seed)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]; trial_meta=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial_seed = int(trial_seed_base + si * 100000 + rep)
            trial_id = f"topo{topo_seed}_ms{mapping_seed}_s{si}_r{rep}"
            trial = sim.run_trial(stim, trial_id, trial_seed=trial_seed)
            obs = export_observation(trial, 'extracellular_sim')
            # ensure no forbidden fields
            for f in FORBIDDEN_FIELDS:
                if f in obs:
                    raise RuntimeError(f'LEAK: {f} in exported observation')
            obs['trial_id'] = trial_id
            obs_list.append(obs); y_list.append(stim)
            trial_meta.append({'trial_id': trial_id, 'stimulus': stim, 'trial_seed': trial_seed, 'topology_seed': topo_seed, 'mapping_seed': mapping_seed, 'encoding_mode': encoding_mode})
    return obs_list, y_list, trial_meta


def split_by_index_per_stim(y_list: List[str], stimuli: List[str], train_frac=0.6, val_frac=0.2):
    # deterministic split by appearance order within each stimulus
    by = {s: [] for s in stimuli}
    for i, y in enumerate(y_list):
        by.setdefault(y, []).append(i)
    train_idx, val_idx, test_idx = [], [], []
    for s in stimuli:
        idxs = by.get(s, [])
        n = len(idxs)
        n_train = max(1, int(round(n * train_frac)))
        n_val = max(1, int(round(n * val_frac)))
        n_test = n - n_train - n_val
        if n_test <= 0:
            n_test = 1
            if n_val > 1: n_val -= 1
            elif n_train > 1: n_train -= 1
        train_idx.extend(idxs[:n_train])
        val_idx.extend(idxs[n_train:n_train+n_val])
        test_idx.extend(idxs[n_train+n_val:n_train+n_val+n_test])
    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def subset(obs, y, meta, idxs):
    return [obs[i] for i in idxs], [y[i] for i in idxs], [meta[i] for i in idxs]


def merge_topos(topo_ds, topo_indices):
    o,y,m=[],[],[]
    for i in topo_indices:
        o.extend(topo_ds[i]['obs']); y.extend(topo_ds[i]['labels']); m.extend(topo_ds[i]['meta'])
    return o,y,m


def run_condition(condition_name: str, encoding_mode: str, stimuli: List[str], n_topologies: int, trials_per_stim: int, n_runs: int, seed0: int):
    print(f'\n=== {condition_name} ({encoding_mode}) ===', flush=True)
    runs=[]
    raw_predictions=[]  # compact
    for run_i in range(n_runs):
        run_seed = seed0 + run_i * 100000
        if encoding_mode == 'fixed_global':
            run_mapping_seed = 0
        elif encoding_mode == 'run_randomized_shared':
            run_mapping_seed = run_seed + 77777
        else:
            run_mapping_seed = None
        topo_ds=[]; topo_infos=[]
        for topo_i in range(n_topologies):
            topo_seed = run_seed + topo_i * 1000 + 1
            mapping_seed = (run_seed + 50000 + topo_i * 997) if encoding_mode == 'topology_randomized' else run_mapping_seed
            obs, labels, meta = generate_topology_dataset(topo_seed, stimuli, trials_per_stim, encoding_mode, int(mapping_seed), trial_seed_base=run_seed + topo_i*1000000)
            topo_ds.append({'obs':obs,'labels':labels,'meta':meta,'topology_seed':topo_seed,'mapping_seed':int(mapping_seed)})
            topo_infos.append({'topology_seed':topo_seed,'mapping_seed':int(mapping_seed),'n_trials':len(labels)})
        # topology split
        n_train = max(1, int(n_topologies*0.6))
        n_val = max(1, int(n_topologies*0.2))
        train_idx = list(range(0, n_train))
        val_idx = list(range(n_train, min(n_train+n_val, n_topologies-1)))
        test_idx = [i for i in range(n_topologies) if i not in train_idx and i not in val_idx]
        if not test_idx:
            test_idx = [val_idx.pop()] if val_idx else [train_idx.pop()]

        # within-topology (per-topology split by trial index)
        within_rows={'neuron_index':[], 'population_invariant':[]}
        for t_i, t in enumerate(topo_ds):
            tr_idx, va_idx, te_idx = split_by_index_per_stim(t['labels'], stimuli)
            tr_o,tr_y,_ = subset(t['obs'],t['labels'],t['meta'],tr_idx)
            te_o,te_y,te_m = subset(t['obs'],t['labels'],t['meta'],te_idx)
            for fs in ['neuron_index','population_invariant']:
                res, raw = evaluate_decoders(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+t_i,feature_set=fs,n_boot=100)
                within_rows[fs].append(res)
                # store only a small sample of raw predictions for audit
                for model_name, rows in raw.items():
                    for row in rows[:3]:
                        raw_predictions.append({'condition':condition_name,'run':run_i,'split':'within_topology','topology':t_i,'feature_set':fs,'model':model_name, **row})
        within_summary={}
        for fs in within_rows:
            model_names = within_rows[fs][0].keys()
            within_summary[fs]={}
            for m in model_names:
                accs=[r[m]['accuracy'] for r in within_rows[fs]]
                bals=[r[m]['balanced_accuracy'] for r in within_rows[fs]]
                within_summary[fs][m]={'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'mean_balanced_accuracy':float(np.mean(bals)),'n_topologies':len(accs)}

        # held-out topology
        tr_o,tr_y,tr_m = merge_topos(topo_ds, train_idx)
        va_o,va_y,va_m = merge_topos(topo_ds, val_idx)
        te_o,te_y,te_m = merge_topos(topo_ds, test_idx)
        # duplicate/leakage checks
        train_ids = set(x['trial_id'] for x in tr_m)
        val_ids = set(x['trial_id'] for x in va_m)
        test_ids = set(x['trial_id'] for x in te_m)
        assert train_ids.isdisjoint(test_ids)
        assert train_ids.isdisjoint(val_ids)
        assert val_ids.isdisjoint(test_ids)
        # observation leakage check
        for obs in te_o[:5]:
            for f in FORBIDDEN_FIELDS:
                assert f not in obs

        heldout={}
        heldout_raw={}
        for fs in ['neuron_index','population_invariant','combined']:
            res, raw = evaluate_decoders(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+999,feature_set=fs,n_boot=200)
            heldout[fs]=res
            heldout_raw[fs]=raw
            for model_name, rows in raw.items():
                for row in rows:
                    raw_predictions.append({'condition':condition_name,'run':run_i,'split':'heldout_topology','feature_set':fs,'model':model_name, **row})

        runs.append({
            'run_index': run_i,
            'run_seed': run_seed,
            'encoding_mode': encoding_mode,
            'run_mapping_seed': run_mapping_seed,
            'n_topologies': n_topologies,
            'train_topology_indices': train_idx,
            'val_topology_indices': val_idx,
            'test_topology_indices': test_idx,
            'topology_info': topo_infos,
            'n_train': len(tr_y), 'n_val': len(va_y), 'n_test': len(te_y),
            'within_topology_summary': within_summary,
            'heldout': heldout,
        })
        print(f'  run {run_i+1}/{n_runs} done (train={len(tr_y)} val={len(va_y)} test={len(te_y)})', flush=True)
    # aggregate
    def agg(feature_set):
        names=list(runs[0]['heldout'][feature_set].keys())
        out={}
        for m in names:
            accs=[r['heldout'][feature_set][m]['accuracy'] for r in runs]
            bals=[r['heldout'][feature_set][m]['balanced_accuracy'] for r in runs]
            out[m]={'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'min_accuracy':float(np.min(accs)),'max_accuracy':float(np.max(accs)),
                    'mean_balanced_accuracy':float(np.mean(bals)),'std_balanced_accuracy':float(np.std(bals)),'n_runs':len(accs),
                    'per_run_accuracy':[float(x) for x in accs]}
        return out
    def agg_within(feature_set):
        names=list(runs[0]['within_topology_summary'][feature_set].keys())
        out={}
        for m in names:
            accs=[r['within_topology_summary'][feature_set][m]['mean_accuracy'] for r in runs]
            out[m]={'mean_accuracy_across_runs':float(np.mean(accs)),'std_accuracy_across_runs':float(np.std(accs)),'n_runs':len(accs)}
        return out
    result = {
        'condition': condition_name,
        'encoding_mode': encoding_mode,
        'stimuli': stimuli,
        'n_stimuli': len(stimuli),
        'n_runs': n_runs,
        'n_topologies_per_run': n_topologies,
        'trials_per_stim_per_topology': trials_per_stim,
        'runs': runs,
        'aggregate_within': {fs: agg_within(fs) for fs in ['neuron_index','population_invariant']},
        'aggregate_heldout': {fs: agg(fs) for fs in ['neuron_index','population_invariant','combined']},
    }
    return result, raw_predictions

def run_shuffled_label_control(stimuli, encoding_mode, mapping_seed, n_reps=100, seed=42, trials_per_stim=20):
    cfg = make_cfg(seed, encoding_mode=encoding_mode, mapping_seed=mapping_seed)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial = sim.run_trial(stim, f'c_{si}_{rep}', trial_seed=seed+si*1000+rep)
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'c_{si}_{rep}'; obs_list.append(o); y_list.append(stim)
    # split
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items):
            (train_o if i < int(len(items)*0.6) else test_o).append(o)
            (train_y if i < int(len(items)*0.6) else test_y).append(y)
    accs=[]
    for i in range(n_reps):
        shuffled=list(train_y); np.random.default_rng(seed+i).shuffle(shuffled)
        dec=SoftmaxDecoder(lr=0.05,epochs=200,l2=0.01,seed=seed+i,feature_mode='combined',feature_set='neuron_index')
        dec.fit(train_o, shuffled)
        preds=[dec.predict(o).predicted_label for o in test_o]
        accs.append(sum(a==b for a,b in zip(preds,test_y))/len(test_y))
    accs=np.array(accs); chance=1.0/len(stimuli)
    return {'name':'shuffled_labels','encoding_mode':encoding_mode,'n_repetitions':n_reps,'chance':chance,'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'min':float(np.min(accs)),'max':float(np.max(accs)),'p95':float(np.quantile(accs,0.95)),'fraction_above_chance_plus_0_1':float(np.mean(accs > chance+0.1)),'n_train':len(train_y),'n_test':len(test_y)}


def run_random_input_control(stimuli, n_reps=20, seed=42, trials_per_stim=20):
    # Generate observations from random/noise-only dynamics (no stimulus encoding), then assign real labels.
    # Decoder should not be able to predict true labels above chance because observations contain no stimulus info.
    cfg = make_cfg(seed, encoding_mode='fixed_global', mapping_seed=0)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            # Use a neutral/empty stimulus and randomize the network by trial seed only; label is the "stimulus" but no stimulus was encoded.
            # Better: run with same null stimulus for all, but keep labels rotating -> should be chance.
            trial = sim.run_trial('', f'null_{si}_{rep}', trial_seed=seed+si*1000+rep)  # empty stimulus => zero encoder output
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'null_{si}_{rep}'; obs_list.append(o); y_list.append(stim)
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items):
            (train_o if i < int(len(items)*0.6) else test_o).append(o)
            (train_y if i < int(len(items)*0.6) else test_y).append(y)
    # also test with actual random-vector observations (metadata-free) to be explicit
    dec=SoftmaxDecoder(lr=0.05,epochs=300,l2=0.01,seed=seed,feature_mode='combined',feature_set='neuron_index')
    dec.fit(train_o, train_y)
    preds=[dec.predict(o).predicted_label for o in test_o]
    acc = sum(a==b for a,b in zip(preds,test_y))/len(test_y)
    return {'name':'random_input_null_stimulus','encoding_mode':'fixed_global','chance':1.0/len(stimuli),'accuracy':float(acc),'n_train':len(train_y),'n_test':len(test_y),'note':'All observations generated with empty stimulus (no encoding); labels assigned arbitrarily. Above-chance would indicate leakage or label imbalance artifact.'}


def run_observation_permutation_control(stimuli, seed=42, trials_per_stim=20):
    # Neuron-identity permutation: permute per-neuron observation vectors consistently? 
    # We permute mean_firing_rate_hz/spike_counts/neuron_types ordering per observation with a random permutation.
    # neuron_index decoder should degrade; population_invariant should be unchanged.
    cfg = make_cfg(seed, encoding_mode='topology_randomized', mapping_seed=12345)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial = sim.run_trial(stim, f'p_{si}_{rep}', trial_seed=seed+si*1000+rep)
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'p_{si}_{rep}'; obs_list.append(o); y_list.append(stim)
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items):
            (train_o if i < int(len(items)*0.6) else test_o).append(o)
            (train_y if i < int(len(items)*0.6) else test_y).append(y)

    def permute_obs(obs, rng):
        o=dict(obs)
        n=o.get('n_neurons',0)
        if n<=0: return o
        perm=rng.permutation(n)
        for k in ['mean_firing_rate_hz','spike_counts','neuron_types']:
            if k in o:
                arr=np.asarray(o[k])
                if arr.shape[0]==n:
                    o[k]=arr[perm].tolist() if isinstance(o[k], list) else arr[perm]
        if 'spike_times_ms' in o and isinstance(o['spike_times_ms'], list) and len(o['spike_times_ms'])==n:
            o['spike_times_ms']=[o['spike_times_ms'][i] for i in perm]
        if 'membrane_mv' in o:
            arr=np.asarray(o['membrane_mv'])
            if arr.ndim==2 and arr.shape[0]==n:
                o['membrane_mv']=arr[perm]
        return o

    rng=np.random.default_rng(seed+999)
    train_p=[permute_obs(o,rng) for o in train_o]
    test_p=[permute_obs(o,rng) for o in test_o]

    out={}
    for fs in ['neuron_index','population_invariant']:
        # unpermuted
        dec=SoftmaxDecoder(lr=0.05,epochs=300,l2=0.01,seed=seed,feature_mode='combined',feature_set=fs)
        dec.fit(train_o,train_y)
        preds=[dec.predict(o).predicted_label for o in test_o]
        acc_unperm=sum(a==b for a,b in zip(preds,test_y))/len(test_y)
        # permuted
        dec2=SoftmaxDecoder(lr=0.05,epochs=300,l2=0.01,seed=seed,feature_mode='combined',feature_set=fs)
        dec2.fit(train_p,train_y)
        preds2=[dec2.predict(o).predicted_label for o in test_p]
        acc_perm=sum(a==b for a,b in zip(preds2,test_y))/len(test_y)
        out[fs]={'accuracy_unpermuted':float(acc_unperm),'accuracy_permuted':float(acc_perm),'chance':1.0/len(stimuli)}
    return {'name':'neuron_identity_permutation','encoding_mode':'topology_randomized','n_train':len(train_y),'n_test':len(test_y),'results':out,
            'expectation':'population_invariant should be unchanged; neuron_index may degrade when neuron identity is scrambled.'}


def run_temporal_shuffle_control(stimuli, seed=42, trials_per_stim=20):
    # Shuffle temporal structure in observations (population_rate_hz and lfp_proxy_mv and spike_times bins)
    cfg = make_cfg(seed, encoding_mode='fixed_global', mapping_seed=0)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial = sim.run_trial(stim, f'ts_{si}_{rep}', trial_seed=seed+si*1000+rep)
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'ts_{si}_{rep}'; obs_list.append(o); y_list.append(stim)
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items):
            (train_o if i < int(len(items)*0.6) else test_o).append(o)
            (train_y if i < int(len(items)*0.6) else test_y).append(y)

    def shuffle_time(obs, rng):
        o=dict(obs)
        for k in ['population_rate_hz','lfp_proxy_mv']:
            if k in o:
                arr=np.asarray(o[k]).copy(); rng.shuffle(arr); o[k]=arr
        if 'membrane_mv' in o:
            arr=np.asarray(o['membrane_mv']).copy()
            if arr.ndim==2:
                # shuffle time axis
                idx=rng.permutation(arr.shape[1]); o['membrane_mv']=arr[:,idx]
        if 'spike_times_ms' in o and isinstance(o['spike_times_ms'], list):
            # shuffle spike times by random reassignment within duration
            dur=float(o.get('duration_ms', 300.0))
            new=[]
            for times in o['spike_times_ms']:
                t=np.asarray(times,dtype=np.float32).copy()
                if len(t)>0:
                    t=rng.uniform(0,dur,size=len(t)).astype(np.float32)
                new.append(t)
            o['spike_times_ms']=new
        return o

    rng=np.random.default_rng(seed+777)
    train_s=[shuffle_time(o,rng) for o in train_o]
    test_s=[shuffle_time(o,rng) for o in test_o]

    out={}
    for name, make in [('temporal_conv', lambda: TemporalConvDecoder(channels=12,kernel_size=3,lr=0.01,epochs=200,l2=0.001,seed=seed,max_steps=64,feature_mode='spike_timing',feature_set='neuron_index')),
                       ('softmax_static', lambda: SoftmaxDecoder(lr=0.05,epochs=300,l2=0.01,seed=seed,feature_mode='combined',feature_set='neuron_index'))]:
        dec=make(); dec.fit(train_o,train_y)
        preds=[dec.predict(o).predicted_label for o in test_o]
        acc_unshuf=sum(a==b for a,b in zip(preds,test_y))/len(test_y)
        dec2=make(); dec2.fit(train_s,train_y)
        preds2=[dec2.predict(o).predicted_label for o in test_s]
        acc_shuf=sum(a==b for a,b in zip(preds2,test_y))/len(test_y)
        out[name]={'accuracy_unshuffled':float(acc_unshuf),'accuracy_temporally_shuffled':float(acc_shuf),'chance':1.0/len(stimuli)}
    return {'name':'temporal_shuffle','encoding_mode':'fixed_global','n_train':len(train_y),'n_test':len(test_y),'results':out,
            'expectation':'Temporal decoder may degrade if it uses temporal structure; static rate/count decoder may be less affected because per-neuron rates/counts remain.'}


def run_mapping_audit():
    # Demonstrate S1: fixed_global uses deterministic char-index structure (ord-based)
    # which creates correlated/stable neuron-index signatures across config seeds.
    # Randomized modes break this by remapping char indices per mapping seed.
    from neurocore.simulator.engine import LinguisticEncoder
    stimuli=['cat','dog','sun','car','tree','book','fish','bird','hand','rain']
    n_input=20
    enc_fixed_1 = LinguisticEncoder(n_input_neurons=n_input, seed=1, mapping_seed=0, encoding_mode='fixed_global')
    enc_fixed_2 = LinguisticEncoder(n_input_neurons=n_input, seed=999, mapping_seed=0, encoding_mode='fixed_global')  # different projection seed, same fixed char-index mapping
    enc_B_run1 = LinguisticEncoder(n_input_neurons=n_input, seed=1, mapping_seed=111, encoding_mode='run_randomized_shared')
    enc_B_run2 = LinguisticEncoder(n_input_neurons=n_input, seed=1, mapping_seed=222, encoding_mode='run_randomized_shared')
    enc_C_topo1 = LinguisticEncoder(n_input_neurons=n_input, seed=1, mapping_seed=1001, encoding_mode='topology_randomized')
    enc_C_topo2 = LinguisticEncoder(n_input_neurons=n_input, seed=1, mapping_seed=1002, encoding_mode='topology_randomized')

    def topk(x,k=5):
        arr = np.asarray(x)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        arr = arr.ravel()
        return [int(i) for i in np.argsort(arr)[-k:][::-1]]
    def overlap(a,b):
        return len(set(a) & set(b))

    rows=[]
    for stim in stimuli:
        a = enc_fixed_1.encode(stim, 100, 1.0, StimulusConfig())
        b = enc_fixed_2.encode(stim, 100, 1.0, StimulusConfig())
        b1 = enc_B_run1.encode(stim, 100, 1.0, StimulusConfig(encoding_mode='run_randomized_shared', mapping_seed=111))
        b2 = enc_B_run2.encode(stim, 100, 1.0, StimulusConfig(encoding_mode='run_randomized_shared', mapping_seed=222))
        c1 = enc_C_topo1.encode(stim, 100, 1.0, StimulusConfig(encoding_mode='topology_randomized', mapping_seed=1001))
        c2 = enc_C_topo2.encode(stim, 100, 1.0, StimulusConfig(encoding_mode='topology_randomized', mapping_seed=1002))
        rows.append({
            'stimulus': stim,
            'fixed_seed1_top5': topk(a),
            'fixed_seed999_top5': topk(b),
            'fixed_top5_overlap_across_config_seeds': overlap(topk(a), topk(b)),
            'fixed_top5_identical_across_config_seeds': topk(a)==topk(b),
            'B_run1_top5': topk(b1),
            'B_run2_top5': topk(b2),
            'B_top5_overlap_across_runs': overlap(topk(b1), topk(b2)),
            'B_top5_identical_across_runs': topk(b1)==topk(b2),
            'C_topo1_top5': topk(c1),
            'C_topo2_top5': topk(c2),
            'C_top5_overlap_across_topologies': overlap(topk(c1), topk(c2)),
            'C_top5_identical_across_topologies': topk(c1)==topk(c2),
        })
    fixed_same = sum(r['fixed_top5_identical_across_config_seeds'] for r in rows)
    b_same = sum(r['B_top5_identical_across_runs'] for r in rows)
    c_same = sum(r['C_top5_identical_across_topologies'] for r in rows)
    fixed_overlap = float(np.mean([r['fixed_top5_overlap_across_config_seeds'] for r in rows]))
    b_overlap = float(np.mean([r['B_top5_overlap_across_runs'] for r in rows]))
    c_overlap = float(np.mean([r['C_top5_overlap_across_topologies'] for r in rows]))
    return {
        'name':'mapping_only_audit',
        'n_stimuli': len(stimuli),
        'fixed_global_same_top5_count': fixed_same,
        'fixed_global_mean_top5_overlap': fixed_overlap,
        'B_same_top5_count_across_runs': b_same,
        'B_mean_top5_overlap_across_runs': b_overlap,
        'C_same_top5_count_across_topologies': c_same,
        'C_mean_top5_overlap_across_topologies': c_overlap,
        'rows': rows,
        'interpretation': (
            'Fixed_global uses deterministic char-index structure (ord(ch)%n etc.), so the same stimulus activates correlated neuron indices '
            'even when projection/config seed differs. Overlap should be materially above random. '
            'B randomizes mapping per run (same within run, different across runs). '
            'C randomizes mapping per topology (different across topologies). '
            'Lower overlap across runs/topologies indicates the shortcut is removed.'
        )
    }


def run_metadata_only_control():
    # Try to predict from an observation containing only allowed non-measurement metadata-like fields.
    # Gateway does not expose label/stimulus/mapping; observation with no measurement content should be useless.
    stimuli=['cat','dog','sun']
    obs = [{'trial_id': f't{i}', 'modality':'extracellular_sim', 'dt_ms':1.0, 'duration_ms':300, 'n_neurons':100, 'measurement_profile':{}} for i in range(30)]
    labels = [stimuli[i % len(stimuli)] for i in range(30)]
    train_o, train_y, test_o, test_y = obs[:21], labels[:21], obs[21:], labels[21:]
    dec = SoftmaxDecoder(lr=0.05,epochs=200,l2=0.01,seed=1,feature_mode='combined',feature_set='neuron_index')
    dec.fit(train_o, train_y)
    preds=[dec.predict(o).predicted_label for o in test_o]
    acc=sum(a==b for a,b in zip(preds,test_y))/len(test_y)
    return {'name':'metadata_only_control','chance':1/3,'accuracy':float(acc),'n_train':len(train_y),'n_test':len(test_y),
            'note':'Observation contains only allowed non-signal metadata fields (no spike/rate/LFP). Should not carry stimulus identity.'}


def run_duplicate_leakage_audit(all_raw_predictions, condition_results):
    issues=[]
    # duplicate trial IDs within split
    for cond in condition_results:
        for run in cond['runs']:
            # check heldout obs ids were disjoint (already asserted) - record here
            pass
    # scan raw predictions for duplicates per condition/run/split/model/feature_set
    seen={}
    dup_count=0
    for row in all_raw_predictions:
        key=(row.get('condition'),row.get('run'),row.get('split'),row.get('feature_set'),row.get('model'),row.get('trial_id'))
        if key in seen:
            dup_count+=1
        seen[key]=True
    # gateway field audit (static)
    forbidden = sorted(list(FORBIDDEN_FIELDS))
    return {
        'name':'duplicate_leakage_detection',
        'raw_prediction_rows_scanned': len(all_raw_predictions),
        'duplicate_prediction_rows': dup_count,
        'forbidden_gateway_fields': forbidden,
        'issues': issues,
        'pass': dup_count==0 and len(issues)==0,
    }

def paired_bootstrap_delta(a_vals, b_vals, n_boot=2000, seed=0):
    # paired bootstrap over runs (cluster = run). a_vals/b_vals same length.
    rng=np.random.default_rng(seed)
    a=np.asarray(a_vals,dtype=np.float64); b=np.asarray(b_vals,dtype=np.float64)
    assert len(a)==len(b) and len(a)>0
    deltas=[]
    n=len(a)
    for _ in range(n_boot):
        idx=rng.integers(0,n,size=n)
        deltas.append(float(np.mean(a[idx]-b[idx])))
    deltas=np.array(deltas)
    obs=float(np.mean(a-b))
    return {'mean_delta':obs, 'ci95_low':float(np.quantile(deltas,0.025)), 'ci95_high':float(np.quantile(deltas,0.975)), 'n_runs':int(n)}


def main():
    t0=time.time()
    stimuli = STIMULI_10
    n_topologies = 6  # 4 train, 1 val, 1 test
    trials_per_stim = 20  # 200 per topology
    n_runs = 5

    manifest = {
        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script': 'scripts/run_phase11_validation.py',
        'stimuli': stimuli,
        'n_stimuli': len(stimuli),
        'n_topologies_per_run': n_topologies,
        'trials_per_stim_per_topology': trials_per_stim,
        'trials_per_topology': len(stimuli)*trials_per_stim,
        'trials_per_run': len(stimuli)*trials_per_stim*n_topologies,
        'n_runs_per_condition': n_runs,
        'conditions': ['A_fixed_global','B_run_randomized_shared','C_topology_randomized'],
        'feature_sets': ['neuron_index','population_invariant','combined'],
        'decoders': ['random','majority','rate_centroid','softmax','mlp','temporal_conv','reservoir','reward_modulated'],
        'notes': 'Temporal RNN omitted from main run for runtime budget; included in codebase. This is documented.'
    }
    jdump('EXPERIMENT_MANIFEST.json', manifest)

    # Stage 0: mapping audit
    print('\n=== Stage 0: Mapping audit ===', flush=True)
    mapping_audit = run_mapping_audit()
    jdump('ENCODER_MAPPING_AUDIT.json', mapping_audit)

    # Stage 1: metadata-only / leakage sanity
    print('\n=== Stage 1: metadata-only control ===', flush=True)
    metadata_ctrl = run_metadata_only_control()

    # Stage 2: Condition A
    cond_a, raw_a = run_condition('A_fixed_global', 'fixed_global', stimuli, n_topologies, trials_per_stim, n_runs, seed0=1000)
    jdump('CONDITION_A_RESULTS.json', cond_a)

    # Stage 3: Condition B
    cond_b, raw_b = run_condition('B_run_randomized_shared', 'run_randomized_shared', stimuli, n_topologies, trials_per_stim, n_runs, seed0=2000)
    jdump('CONDITION_B_RESULTS.json', cond_b)

    # Stage 4: Condition C
    cond_c, raw_c = run_condition('C_topology_randomized', 'topology_randomized', stimuli, n_topologies, trials_per_stim, n_runs, seed0=3000)
    jdump('CONDITION_C_RESULTS.json', cond_c)

    all_raw = raw_a + raw_b + raw_c

    # Stage 5: negative controls
    print('\n=== Stage 5: Negative controls ===', flush=True)
    controls = {}
    controls['shuffled_labels_fixed_global'] = run_shuffled_label_control(stimuli,'fixed_global',0,n_reps=100,seed=5000,trials_per_stim=20)
    print('  shuffled fixed done', flush=True)
    controls['shuffled_labels_topology_randomized'] = run_shuffled_label_control(stimuli,'topology_randomized',9999,n_reps=100,seed=6000,trials_per_stim=20)
    print('  shuffled topo-rand done', flush=True)
    controls['random_input_null_stimulus'] = run_random_input_control(stimuli, seed=7000, trials_per_stim=20)
    print('  random-input done', flush=True)
    controls['metadata_only'] = metadata_ctrl
    print('  metadata-only done', flush=True)
    controls['observation_permutation'] = run_observation_permutation_control(stimuli, seed=8000, trials_per_stim=20)
    print('  observation permutation done', flush=True)
    controls['temporal_shuffle'] = run_temporal_shuffle_control(stimuli, seed=9000, trials_per_stim=20)
    print('  temporal shuffle done', flush=True)
    controls['mapping_audit'] = mapping_audit
    controls['duplicate_leakage'] = run_duplicate_leakage_audit(all_raw, [cond_a, cond_b, cond_c])
    print('  duplicate/leakage audit done', flush=True)
    jdump('NEGATIVE_CONTROL_RESULTS.json', controls)

    # Derived summaries
    # Topology generalization (held-out topology only)
    topo_gen = {}
    for cond in [cond_a, cond_b, cond_c]:
        topo_gen[cond['condition']] = {
            'aggregate_heldout_neuron_index': cond['aggregate_heldout']['neuron_index'],
            'aggregate_heldout_population_invariant': cond['aggregate_heldout']['population_invariant'],
            'aggregate_heldout_combined': cond['aggregate_heldout']['combined'],
            'per_run': [{
                'run': r['run_index'],
                'test_topologies': r['test_topology_indices'],
                'n_test': r['n_test'],
                'neuron_index': {m: {'accuracy': r['heldout']['neuron_index'][m]['accuracy'], 'balanced_accuracy': r['heldout']['neuron_index'][m]['balanced_accuracy'], 'ci95': r['heldout']['neuron_index'][m].get('accuracy_ci95')} for m in r['heldout']['neuron_index']},
                'population_invariant': {m: {'accuracy': r['heldout']['population_invariant'][m]['accuracy'], 'balanced_accuracy': r['heldout']['population_invariant'][m]['balanced_accuracy'], 'ci95': r['heldout']['population_invariant'][m].get('accuracy_ci95')} for m in r['heldout']['population_invariant']},
            } for r in cond['runs']]
        }
    jdump('TOPOLOGY_GENERALIZATION.json', topo_gen)

    # Feature ablation / comparison
    feature_comp = {}
    for cond in [cond_a, cond_b, cond_c]:
        feature_comp[cond['condition']] = {}
        for fs in ['neuron_index','population_invariant','combined']:
            feature_comp[cond['condition']][fs] = cond['aggregate_heldout'][fs]
    jdump('FEATURE_ABLATION.json', feature_comp)

    # Temporal results (temporal_conv + reservoir as temporal-capable; RNN omitted)
    temporal = {}
    for cond in [cond_a, cond_b, cond_c]:
        temporal[cond['condition']] = {}
        for fs in ['neuron_index','population_invariant']:
            temporal[cond['condition']][fs] = {m: cond['aggregate_heldout'][fs][m] for m in ['temporal_conv','reservoir'] if m in cond['aggregate_heldout'][fs]}
    jdump('TEMPORAL_RESULTS.json', temporal)

    # Paired comparisons (over runs) - key claims
    paired = {}
    for model in ['softmax','mlp','rate_centroid','temporal_conv','reservoir']:
        paired[model] = {}
        for fs in ['neuron_index','population_invariant']:
            a = [r['heldout'][fs][model]['accuracy'] for r in cond_a['runs']]
            b = [r['heldout'][fs][model]['accuracy'] for r in cond_b['runs']]
            c = [r['heldout'][fs][model]['accuracy'] for r in cond_c['runs']]
            paired[model][fs] = {
                'A_minus_B': paired_bootstrap_delta(a,b,n_boot=2000,seed=1),
                'A_minus_C': paired_bootstrap_delta(a,c,n_boot=2000,seed=2),
                'B_minus_C': paired_bootstrap_delta(b,c,n_boot=2000,seed=3),
                'A_mean': float(np.mean(a)), 'B_mean': float(np.mean(b)), 'C_mean': float(np.mean(c)),
            }
    jdump('PAIRED_COMPARISONS.json', paired)

    # Config snapshot / hashes
    config_snapshot = {
        'script_sha256': hashlib.sha256((ROOT/'scripts/run_phase11_validation.py').read_bytes()).hexdigest(),
        'engine_sha256': hashlib.sha256((ROOT/'neurocore/simulator/engine.py').read_bytes()).hexdigest(),
        'decoder_base_sha256': hashlib.sha256((ROOT/'neurocore/decoder/base.py').read_bytes()).hexdigest(),
        'gateway_sha256': hashlib.sha256((ROOT/'neurocore/observation_gateway/gateway.py').read_bytes()).hexdigest(),
        'manifest': manifest,
        'preregistered_primary_outcome': 'held-out-topology accuracy/balanced accuracy per condition/feature_set/decoder vs chance and controls',
        'random_seeds': {'condition_A_seed0':1000,'condition_B_seed0':2000,'condition_C_seed0':3000,'controls':{'shuffled':5000,'shuffled_c':6000,'random_input':7000,'perm':8000,'temporal_shuffle':9000}},
    }
    jdump('CONFIG_SNAPSHOT.json', config_snapshot)

    # Save raw predictions (compact) - can be large, save as jsonl-ish json
    raw_path = ART / 'RAW_PREDICTIONS.json'
    raw_path.write_text(json.dumps({'n_rows':len(all_raw),'rows':all_raw}, default=str), encoding='utf-8')
    print(f'wrote RAW_PREDICTIONS.json ({len(all_raw)} rows)', flush=True)

    # Result summary
    elapsed = round(time.time()-t0,2)
    summary = {
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': elapsed,
        'status': 'completed',
        'stimuli': stimuli,
        'n_stimuli': len(stimuli),
        'n_topologies_per_run': n_topologies,
        'trials_per_stim_per_topology': trials_per_stim,
        'trials_per_run': len(stimuli)*trials_per_stim*n_topologies,
        'n_runs_per_condition': n_runs,
        'total_unique_simulation_trials': 3*n_runs*len(stimuli)*n_topologies*trials_per_stim,
        'chance_accuracy': 1.0/len(stimuli),
        'conditions': {
            'A_fixed_global': {'aggregate_heldout': cond_a['aggregate_heldout']},
            'B_run_randomized_shared': {'aggregate_heldout': cond_b['aggregate_heldout']},
            'C_topology_randomized': {'aggregate_heldout': cond_c['aggregate_heldout']},
        },
        'paired_comparisons_selected': paired,
        'negative_controls': {k:(v if k!='mapping_audit' else {'fixed_same_top5':v['fixed_global_same_top5_count'],'fixed_mean_overlap':v['fixed_global_mean_top5_overlap'],'B_same':v['B_same_top5_count_across_runs'],'B_mean_overlap':v['B_mean_top5_overlap_across_runs'],'C_same':v['C_same_top5_count_across_topologies'],'C_mean_overlap':v['C_mean_top5_overlap_across_topologies']}) for k,v in controls.items()},
        'notes': [
            'Temporal RNN decoder was not included in the main Phase 11 run due to runtime budget; temporal_conv and reservoir were included as temporal baselines. This is documented.',
            'Trial-level bootstrap CIs are approximate; run-level aggregation is the primary cluster-level uncertainty summary (n_runs=5).',
            'No real-neural-data claims. LFP/EEG are synthetic proxies.',
            'Condition A is a shortcut-sensitive baseline, not proof of representation learning.',
        ],
        'platform': platform.platform(),
        'python': sys.version,
    }
    jdump('RESULTS_SUMMARY.json', summary)
    print(f'\nDONE in {elapsed}s', flush=True)

if __name__ == '__main__':
    main()
