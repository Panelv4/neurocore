from __future__ import annotations
import json, time, platform, sys, hashlib, math
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.evaluation.metrics import classification_metrics_with_ci
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder, TemporalConvDecoder
from neurocore.decoder.reward import RewardModulatedDecoder
from neurocore.decoder.classical import MLPDecoder, ReservoirDecoder
from neurocore.decoder.base import extract_observation_features, align_feature_vector

ART = ROOT / 'artifacts' / 'phase12'
ART.mkdir(parents=True, exist_ok=True)

# --- Stimulus sets ---
STIMULUS_SETS = {
    'S0_original': ['cat','dog','sun','car','tree','book','fish','bird','hand','rain'],
    'S1_length_matched': ['bark','clam','dune','frog','hawk','limp','nest','pond','reef','swim'],
    'S2_anagram_order': ['tops','stop','pots','opts','post','spot','ptos','tpos','opst','sotp'],
}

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

def stimulus_stats(stimulus: str) -> Dict[str, Any]:
    chars = list(stimulus.lower())
    gains = [0.6 + 0.4 * ((ord(ch) % 10) / 10.0) for ch in chars]
    ords = [ord(ch) for ch in chars]
    freq = np.zeros(26, dtype=np.float32)
    for ch in chars:
        if 'a' <= ch <= 'z':
            freq[ord(ch)-ord('a')] += 1
    return {
        'stimulus': stimulus,
        'length': len(chars),
        'sum_gain': float(sum(gains)),
        'mean_gain': float(np.mean(gains)),
        'std_gain': float(np.std(gains)),
        'unique_chars': len(set(chars)),
        'sum_ord': int(sum(ords)),
        'mean_ord': float(np.mean(ords)),
        'char_freq': freq.tolist(),
        'gains': gains,
        'ords': ords,
    }

def input_stats_features(stimulus: str, mode: str = 'coarse') -> np.ndarray:
    s = stimulus_stats(stimulus)
    chars = list(stimulus.lower())
    if mode == 'coarse':
        # length/energy stats only - no char identity, no order
        return np.array([s['length'], s['sum_gain'], s['mean_gain'], s['std_gain'], s['unique_chars'], s['mean_ord']], dtype=np.float32)
    elif mode == 'charfreq':
        # coarse + character frequency (identity, not order)
        return np.array([s['length'], s['sum_gain'], s['mean_gain'], s['std_gain'], s['unique_chars'], s['mean_ord']] + s['char_freq'], dtype=np.float32)
    elif mode == 'full_order':
        # charfreq + per-position ordinal (order-sensitive) - diagnostic upper bound
        pos = [ord(c) for c in chars] + [0] * (8 - len(chars))
        return np.array([s['length'], s['sum_gain'], s['mean_gain'], s['std_gain'], s['unique_chars'], s['mean_ord']] + s['char_freq'] + pos[:8], dtype=np.float32)
    else:
        raise ValueError(mode)

class InputStatsDecoder:
    """Diagnostic baseline: classifies from stimulus-string statistics only (no neural simulation)."""
    name = 'input_stats_decoder'
    version = '0.1.0'
    def __init__(self, mode='coarse', lr=0.05, epochs=400, l2=0.01, seed=42):
        self.mode = mode
        self.lr=lr; self.epochs=epochs; self.l2=l2; self.seed=seed
        self.labels=[]; self.label_to_idx={}; self.W=None; self.b=None; self.mean_=None; self.std_=None
        self.name = f'input_stats_{mode}'
    def _feat(self, stimulus: str): return input_stats_features(stimulus, self.mode).astype(np.float64)
    def fit_from_stimuli(self, stimuli: List[str], labels: List[str]):
        X = np.stack([self._feat(s) for s in stimuli])
        self.mean_=X.mean(axis=0); self.std_=X.std(axis=0); self.std_=np.where(self.std_<1e-6,1.0,self.std_)
        Xs=(X-self.mean_)/self.std_
        self.labels=sorted(list(set(labels))); self.label_to_idx={l:i for i,l in enumerate(self.labels)}
        y=np.array([self.label_to_idx[l] for l in labels],dtype=np.int64)
        n,d=Xs.shape; k=len(self.labels); rng=np.random.default_rng(self.seed)
        self.W=rng.normal(0,0.01,size=(d,k)); self.b=np.zeros((k,),dtype=np.float64)
        Y=np.zeros((n,k)); Y[np.arange(n),y]=1.0
        for _ in range(self.epochs):
            logits=Xs@self.W+self.b; logits=logits-logits.max(axis=1,keepdims=True)
            P=np.exp(logits); P=P/P.sum(axis=1,keepdims=True)
            grad=(P-Y)/n; self.W -= self.lr*(Xs.T@grad + self.l2*self.W); self.b -= self.lr*grad.mean(axis=0)
    def predict_stimulus(self, stimulus: str, trial_id: str=''):
        from neurocore.decoder.base import Prediction
        x=self._feat(stimulus).reshape(1,-1)
        xs=(x-self.mean_)/self.std_
        logits=(xs@self.W+self.b).ravel(); logits=logits-logits.max(); p=np.exp(logits); p=p/p.sum()
        probs={l:float(p[i]) for l,i in self.label_to_idx.items()}
        pred=max(probs,key=probs.get)
        return Prediction(trial_id, pred, float(probs[pred]), self.name, self.version, probs, {'baseline_mode':self.mode})

def balanced_accuracy_from_confusion(confusion: Any, labels: List[str]) -> float:
    recalls = []
    if isinstance(confusion, dict):
        for lab in labels:
            row = confusion.get(lab, {})
            tp = float(row.get(lab, 0))
            total = float(sum(row.values()))
            recalls.append(tp/total if total > 0 else 0.0)
    else:
        mat = np.asarray(confusion, dtype=np.float64)
        for i in range(len(labels)):
            total = float(mat[i].sum()) if i < mat.shape[0] else 0.0
            tp = float(mat[i, i]) if i < mat.shape[0] and i < mat.shape[1] else 0.0
            recalls.append(tp/total if total > 0 else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0

def make_neural_decoders(stimuli: List[str], seed: int, feature_set: str) -> List[Tuple[str, Any]]:
    return [
        ('random', RandomDecoder(labels=stimuli, seed=seed)),
        ('majority', MajorityDecoder(labels=stimuli)),
        ('rate_centroid', RateCentroidDecoder(feature_mode='combined', feature_set=feature_set)),
        ('softmax', SoftmaxDecoder(lr=0.05, epochs=400, l2=0.01, seed=seed, feature_mode='combined', feature_set=feature_set)),
        ('mlp', MLPDecoder(hidden_size=32, lr=0.01, epochs=400, l2=0.001, seed=seed, feature_mode='combined', feature_set=feature_set)),
        ('temporal_conv', TemporalConvDecoder(channels=12, kernel_size=3, lr=0.01, epochs=200, l2=0.001, seed=seed, max_steps=64, feature_mode='spike_timing', feature_set=feature_set)),
        ('reward_modulated', RewardModulatedDecoder(labels=stimuli, lr=0.01, seed=seed, feature_mode='combined', feature_set=feature_set)),
    ]

def fit_predict_neural(dec, train_obs, train_y, test_obs):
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

def evaluate_neural(train_obs, train_y, test_obs, test_y, stimuli, seed, feature_set, n_boot=200):
    results={}; all_raw={}
    for name, dec in make_neural_decoders(stimuli, seed, feature_set):
        preds, confs, raw = fit_predict_neural(dec, train_obs, train_y, test_obs)
        m = classification_metrics_with_ci(test_y, preds, stimuli, n_boot=n_boot, confidence=0.95, seed=seed)
        m.pop('predictions', None)
        m['balanced_accuracy'] = balanced_accuracy_from_confusion(m.get('confusion_matrix', {}), stimuli)
        m['mean_confidence'] = float(np.mean(confs)) if confs else None
        m['feature_set'] = feature_set
        m['decoder'] = name
        for r, yt in zip(raw, test_y):
            r['true_label'] = yt
            r['correct'] = (r['predicted'] == yt)
        results[name] = m
        all_raw[name] = raw
    return results, all_raw

def evaluate_input_stats_baseline(train_stimuli, train_y, test_stimuli, test_y, stimuli, seed, n_boot=200):
    # Diagnostic: uses stimulus-string statistics only (no neural observations)
    results={}
    for mode in ['coarse', 'charfreq', 'full_order']:
        dec = InputStatsDecoder(mode=mode, lr=0.05, epochs=500, l2=0.01, seed=seed)
        dec.fit_from_stimuli(train_stimuli, train_y)
        preds=[]; confs=[]
        for s in test_stimuli:
            p = dec.predict_stimulus(s)
            preds.append(p.predicted_label); confs.append(float(p.confidence))
        m = classification_metrics_with_ci(test_y, preds, stimuli, n_boot=n_boot, confidence=0.95, seed=seed)
        m.pop('predictions', None)
        m['balanced_accuracy'] = balanced_accuracy_from_confusion(m.get('confusion_matrix', {}), stimuli)
        m['mean_confidence'] = float(np.mean(confs)) if confs else None
        m['decoder'] = dec.name
        m['feature_set'] = f'input_stats:{mode}'
        results[dec.name] = m
    return results

def generate_topology_dataset(topo_seed, stimuli, trials_per_stim, encoding_mode, mapping_seed, trial_seed_base):
    cfg = make_cfg(topo_seed, encoding_mode=encoding_mode, mapping_seed=mapping_seed)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]; trial_meta=[]; stim_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial_seed = int(trial_seed_base + si * 100000 + rep)
            trial_id = f"topo{topo_seed}_ms{mapping_seed}_s{si}_r{rep}"
            trial = sim.run_trial(stim, trial_id, trial_seed=trial_seed)
            obs = export_observation(trial, 'extracellular_sim')
            for f in FORBIDDEN_FIELDS:
                if f in obs:
                    raise RuntimeError(f'LEAK: {f} in exported observation')
            obs['trial_id'] = trial_id
            obs_list.append(obs); y_list.append(stim); stim_list.append(stim)
            trial_meta.append({'trial_id': trial_id, 'stimulus': stim, 'trial_seed': trial_seed, 'topology_seed': topo_seed, 'mapping_seed': mapping_seed, 'encoding_mode': encoding_mode})
    return obs_list, y_list, trial_meta, stim_list

def split_by_index_per_stim(y_list: List[str], stimuli: List[str], train_frac=0.6, val_frac=0.2):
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

def subset(obs, y, meta, stims, idxs):
    return [obs[i] for i in idxs], [y[i] for i in idxs], [meta[i] for i in idxs], [stims[i] for i in idxs]

def merge_topos(topo_ds, topo_indices):
    o,y,m,s=[],[],[],[]
    for i in topo_indices:
        o.extend(topo_ds[i]['obs']); y.extend(topo_ds[i]['labels']); m.extend(topo_ds[i]['meta']); s.extend(topo_ds[i]['stimuli'])
    return o,y,m,s

def run_condition_set(condition_name, encoding_mode, stimuli, n_topologies, trials_per_stim, n_runs, seed0):
    print(f'\n=== {condition_name} | {len(stimuli)} stimuli | {encoding_mode} ===', flush=True)
    runs=[]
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
            obs, labels, meta, stims = generate_topology_dataset(topo_seed, stimuli, trials_per_stim, encoding_mode, int(mapping_seed), trial_seed_base=run_seed + topo_i*1000000)
            topo_ds.append({'obs':obs,'labels':labels,'meta':meta,'stimuli':stims,'topology_seed':topo_seed,'mapping_seed':int(mapping_seed)})
            topo_infos.append({'topology_seed':topo_seed,'mapping_seed':int(mapping_seed),'n_trials':len(labels)})

        n_train = max(1, int(n_topologies*0.6))
        n_val = max(1, int(n_topologies*0.2))
        train_idx = list(range(0, n_train))
        val_idx = list(range(n_train, min(n_train+n_val, n_topologies-1)))
        test_idx = [i for i in range(n_topologies) if i not in train_idx and i not in val_idx]
        if not test_idx:
            test_idx = [val_idx.pop()] if val_idx else [train_idx.pop()]

        # within-topology
        within_rows={'neuron_index':[], 'population_invariant':[]}
        for t_i, t in enumerate(topo_ds):
            tr_idx, va_idx, te_idx = split_by_index_per_stim(t['labels'], stimuli)
            tr_o,tr_y,_,tr_s = subset(t['obs'],t['labels'],t['meta'],t['stimuli'],tr_idx)
            te_o,te_y,_,te_s = subset(t['obs'],t['labels'],t['meta'],t['stimuli'],te_idx)
            for fs in ['neuron_index','population_invariant']:
                res,_ = evaluate_neural(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+t_i,feature_set=fs,n_boot=50)
                within_rows[fs].append(res)
        within_summary={}
        for fs in within_rows:
            model_names = within_rows[fs][0].keys()
            within_summary[fs]={}
            for m in model_names:
                accs=[r[m]['accuracy'] for r in within_rows[fs]]
                bals=[r[m]['balanced_accuracy'] for r in within_rows[fs]]
                within_summary[fs][m]={'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'mean_balanced_accuracy':float(np.mean(bals)),'n_topologies':len(accs)}

        # held-out topology
        tr_o,tr_y,tr_m,tr_s = merge_topos(topo_ds, train_idx)
        va_o,va_y,va_m,va_s = merge_topos(topo_ds, val_idx)
        te_o,te_y,te_m,te_s = merge_topos(topo_ds, test_idx)
        # leakage checks
        train_ids=set(x['trial_id'] for x in tr_m); test_ids=set(x['trial_id'] for x in te_m); val_ids=set(x['trial_id'] for x in va_m)
        assert train_ids.isdisjoint(test_ids); assert train_ids.isdisjoint(val_ids); assert val_ids.isdisjoint(test_ids)
        for obs in te_o[:5]:
            for f in FORBIDDEN_FIELDS:
                assert f not in obs

        heldout={}
        for fs in ['neuron_index','population_invariant']:
            res,_ = evaluate_neural(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+999,feature_set=fs,n_boot=100)
            heldout[fs]=res

        # input-stats baseline (diagnostic: uses stimulus strings, no neural obs)
        input_stats = evaluate_input_stats_baseline(tr_s, tr_y, te_s, te_y, stimuli, seed=run_seed+777, n_boot=100)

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
            'input_stats_baseline': input_stats,
        })
        print(f'  run {run_i+1}/{n_runs} done (n_test={len(te_y)})', flush=True)

    def agg_heldout(fs):
        names=list(runs[0]['heldout'][fs].keys())
        out={}
        for m in names:
            accs=[r['heldout'][fs][m]['accuracy'] for r in runs]
            bals=[r['heldout'][fs][m]['balanced_accuracy'] for r in runs]
            out[m]={'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'min_accuracy':float(np.min(accs)),'max_accuracy':float(np.max(accs)),
                    'mean_balanced_accuracy':float(np.mean(bals)),'per_run_accuracy':[float(x) for x in accs],'n_runs':len(accs)}
        return out
    def agg_input_stats():
        names=list(runs[0]['input_stats_baseline'].keys())
        out={}
        for m in names:
            accs=[r['input_stats_baseline'][m]['accuracy'] for r in runs]
            bals=[r['input_stats_baseline'][m]['balanced_accuracy'] for r in runs]
            out[m]={'mean_accuracy':float(np.mean(accs)),'std_accuracy':float(np.std(accs)),'mean_balanced_accuracy':float(np.mean(bals)),'per_run_accuracy':[float(x) for x in accs],'n_runs':len(accs)}
        return out
    def agg_within(fs):
        names=list(runs[0]['within_topology_summary'][fs].keys())
        out={}
        for m in names:
            accs=[r['within_topology_summary'][fs][m]['mean_accuracy'] for r in runs]
            out[m]={'mean_accuracy_across_runs':float(np.mean(accs)),'std_accuracy_across_runs':float(np.std(accs)),'n_runs':len(accs)}
        return out

    return {
        'condition': condition_name,
        'encoding_mode': encoding_mode,
        'stimuli': stimuli,
        'n_stimuli': len(stimuli),
        'n_runs': n_runs,
        'n_topologies_per_run': n_topologies,
        'trials_per_stim_per_topology': trials_per_stim,
        'runs': runs,
        'aggregate_within': {fs: agg_within(fs) for fs in ['neuron_index','population_invariant']},
        'aggregate_heldout': {fs: agg_heldout(fs) for fs in ['neuron_index','population_invariant']},
        'aggregate_input_stats_baseline': agg_input_stats(),
    }

def stimulus_matching_report():
    report = {}
    for name, stimuli in STIMULUS_SETS.items():
        stats = [stimulus_stats(s) for s in stimuli]
        # pairwise distances on coarse features
        feats = np.stack([input_stats_features(s,'coarse') for s in stimuli])
        freq_feats = np.stack([input_stats_features(s,'charfreq') for s in stimuli])
        dists=[]; freq_dists=[]
        for i in range(len(stimuli)):
            for j in range(i+1,len(stimuli)):
                dists.append(float(np.linalg.norm(feats[i]-feats[j])))
                freq_dists.append(float(np.linalg.norm(freq_feats[i]-freq_feats[j])))
        report[name] = {
            'stimuli': stimuli,
            'n': len(stimuli),
            'stats': stats,
            'all_same_length': len(set(s['length'] for s in stats)) == 1,
            'all_same_sum_gain': len(set(round(s['sum_gain'],6) for s in stats)) == 1,
            'all_same_charfreq': all(s['char_freq']==stats[0]['char_freq'] for s in stats),
            'coarse_min_pairwise_dist': min(dists) if dists else 0.0,
            'coarse_mean_pairwise_dist': float(np.mean(dists)) if dists else 0.0,
            'charfreq_min_pairwise_dist': min(freq_dists) if freq_dists else 0.0,
            'charfreq_mean_pairwise_dist': float(np.mean(freq_dists)) if freq_dists else 0.0,
        }
    return report


def main():
    t0=time.time()
    manifest = {
        'created_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'script': 'scripts/run_phase12_validation.py',
        'phase11_baseline_commit': '53e24c0',
        'stimulus_sets': {k:v for k,v in STIMULUS_SETS.items()},
        'n_runs': 5,
        'n_topologies_per_run': 6,
        'trials_per_stim_per_topology': 20,
        'conditions_run': {
            'S0_original': ['C_topology_randomized'],
            'S1_length_matched': ['A_fixed_global','B_run_randomized_shared','C_topology_randomized'],
            'S2_anagram_order': ['A_fixed_global','B_run_randomized_shared','C_topology_randomized'],
        },
        'notes': 'S0 A/B reference exists in Phase 11 artifacts; Phase 12 reruns C for consistency plus S1/S2 controlled experiments.'
    }
    jdump('EXPERIMENT_MANIFEST.json', manifest)

    # Stage 1: stimulus matching report
    print('\n=== Stage 1: Stimulus matching ===', flush=True)
    match = stimulus_matching_report()
    jdump('STIMULUS_MATCHING_RESULTS.json', match)

    # Input stats baseline (already computed but save formally with matching report context)
    # (INPUT_STATISTICS_BASELINE.json already written)

    all_results = {}
    raw_summary = {}

    def save_partial():
        jdump('ENCODER_CONDITION_RESULTS.json', all_results)

    # S0 Condition C reference
    res = run_condition_set('S0_C_topology_randomized', 'topology_randomized', STIMULUS_SETS['S0_original'], 6, 20, 5, seed0=1000)
    all_results['S0_original__C_topology_randomized'] = res
    save_partial()

    # S1 length-matched
    res = run_condition_set('S1_A_fixed_global', 'fixed_global', STIMULUS_SETS['S1_length_matched'], 6, 20, 5, seed0=2000)
    all_results['S1_length_matched__A_fixed_global'] = res
    save_partial()
    res = run_condition_set('S1_B_run_randomized_shared', 'run_randomized_shared', STIMULUS_SETS['S1_length_matched'], 6, 20, 5, seed0=3000)
    all_results['S1_length_matched__B_run_randomized_shared'] = res
    save_partial()
    res = run_condition_set('S1_C_topology_randomized', 'topology_randomized', STIMULUS_SETS['S1_length_matched'], 6, 20, 5, seed0=4000)
    all_results['S1_length_matched__C_topology_randomized'] = res
    save_partial()

    # S2 anagram
    res = run_condition_set('S2_A_fixed_global', 'fixed_global', STIMULUS_SETS['S2_anagram_order'], 6, 20, 5, seed0=5000)
    all_results['S2_anagram_order__A_fixed_global'] = res
    save_partial()
    res = run_condition_set('S2_B_run_randomized_shared', 'run_randomized_shared', STIMULUS_SETS['S2_anagram_order'], 6, 20, 5, seed0=6000)
    all_results['S2_anagram_order__B_run_randomized_shared'] = res
    save_partial()
    res = run_condition_set('S2_C_topology_randomized', 'topology_randomized', STIMULUS_SETS['S2_anagram_order'], 6, 20, 5, seed0=7000)
    all_results['S2_anagram_order__C_topology_randomized'] = res
    save_partial()

    jdump('ENCODER_CONDITION_RESULTS.json', all_results)

    # Compact summary
    summary = {
        'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'elapsed_seconds': round(time.time()-t0,2),
        'stimulus_sets': {k:v for k,v in STIMULUS_SETS.items()},
        'results': {}
    }
    for key, res in all_results.items():
        summary['results'][key] = {
            'stimuli': res['stimuli'],
            'condition': res['condition'],
            'aggregate_heldout_neuron_index': res['aggregate_heldout']['neuron_index'],
            'aggregate_heldout_population_invariant': res['aggregate_heldout']['population_invariant'],
            'aggregate_input_stats_baseline': res['aggregate_input_stats_baseline'],
            'aggregate_within_neuron_index': res['aggregate_within']['neuron_index'],
            'aggregate_within_population_invariant': res['aggregate_within']['population_invariant'],
        }
    jdump('RESULTS_SUMMARY.json', summary)
    print(f'\nDONE in {summary["elapsed_seconds"]}s', flush=True)

if __name__ == '__main__':
    main()
