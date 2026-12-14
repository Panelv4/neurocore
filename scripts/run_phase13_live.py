from __future__ import annotations
import json, time, platform, sys, hashlib, math, os, traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.evaluation.metrics import classification_metrics_with_ci
from neurocore.decoder.baselines import RandomDecoder, MajorityDecoder, RateCentroidDecoder
from neurocore.decoder.temporal import SoftmaxDecoder
from neurocore.decoder.classical import MLPDecoder
from neurocore.decoder.base import extract_observation_features, align_feature_vector

ART = ROOT / 'artifacts' / 'phase13_live'
ART.mkdir(parents=True, exist_ok=True)
STATUS = ART / 'status.json'

STIMULUS_SETS = {
    'S1_length_matched': ['bark','clam','dune','frog','hawk','limp','nest','pond','reef','swim'],
    'S2a_opst_anagram': ['opts','post','pots','spot','stop','tops','opst','ptos','sotp','tpos'],
    'S2b_aert_anagram': ['aert','aret','eart','erat','raet','rate','taer','tare','tear','tera'],
    'S2c_elms_anagram': ['elms','emls','lems','lmes','mels','mles','selm','seml','slem','smel'],
}

COMBOS = [
    {'name':'S1_length_matched / C_topology_randomized', 'set':'S1_length_matched', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S2a_opst_anagram / C_topology_randomized', 'set':'S2a_opst_anagram', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S2b_aert_anagram / C_topology_randomized', 'set':'S2b_aert_anagram', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S2c_elms_anagram / C_topology_randomized', 'set':'S2c_elms_anagram', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S2a_opst_anagram / A_fixed_global (reference)', 'set':'S2a_opst_anagram', 'condition':'A_fixed_global', 'encoding_mode':'fixed_global'},
]

N_RUNS = 8
N_TOPOLOGIES = 8  # 5 train, 1 val, 2 test
N_TRAIN = 5
N_VAL = 1
# rest test
TRIALS_PER_STIM = 15

start_time = time.time()
state = {
    'status': 'running',
    'updated_at_utc': None,
    'elapsed_seconds': 0,
    'eta_seconds': None,
    'trials_completed': 0,
    'trials_target': len(COMBOS) * N_RUNS * N_TOPOLOGIES * 10 * TRIALS_PER_STIM,
    'progress': {'percent': 0.0, 'completed_steps': 0, 'total_steps': len(COMBOS) * N_RUNS},
    'current_step': 'starting',
    'log': [],
    'matrix': [],
    'details': {},
    'brain': None,
}

# initialize matrix
for c in COMBOS:
    state['matrix'].append({
        'name': c['name'],
        'status': 'pending',
        'runs_completed': 0,
        'runs_total': N_RUNS,
        'popinv_softmax_mean': None,
        'popinv_softmax_std': None,
        'neuron_softmax_mean': None,
        'neuron_softmax_std': None,
        'input_stats_coarse': 0.1 if 'anagram' in c['set'] else 0.9,
        'note': ''
    })


def log(msg: str):
    ts = time.strftime('%H:%M:%S', time.gmtime())
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    state['log'].append(line)
    state['log'] = state['log'][-300:]


def save_status():
    state['updated_at_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    state['elapsed_seconds'] = round(time.time() - start_time, 2)
    done = state['progress']['completed_steps']
    total = state['progress']['total_steps']
    state['progress']['percent'] = round((done / total * 100) if total else 0.0, 2)
    # ETA
    if done > 0 and done < total:
        rate = state['elapsed_seconds'] / done
        state['eta_seconds'] = round(rate * (total - done), 1)
    elif done >= total:
        state['eta_seconds'] = 0
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, default=str), encoding='utf-8')
    tmp.replace(STATUS)


def jdump(name, obj):
    p = ART / name
    p.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x)), encoding='utf-8')
    log(f'wrote {name}')


def make_cfg(seed, *, encoding_mode='fixed_global', mapping_seed=0, n_exc=80, n_inh=20, duration_ms=300, noise=0.8):
    stim = StimulusConfig(encoding_mode=encoding_mode, mapping_seed=int(mapping_seed))
    return NetworkConfig(n_excitatory=n_exc, n_inhibitory=n_inh, duration_ms=duration_ms, dt_ms=1.0,
                         seed=seed, model='lif', noise_std_mv=noise, stimulus=stim)


def brain_snapshot_from_trial(trial, condition_name, topology_seed, mapping_seed, stim, max_edges=250):
    rates = []
    for i, times in enumerate(trial.spike_times_ms):
        count = len(times)
        rates.append(float(count / max(trial.duration_ms/1000.0, 1e-9)))
    n = trial.n_neurons
    # simple deterministic layout: circle by type
    nodes = []
    exc_i = 0; inh_i = 0
    n_exc = int(np.sum(trial.neuron_types == 0))
    n_inh = int(np.sum(trial.neuron_types == 1))
    for i in range(n):
        is_inh = int(trial.neuron_types[i]) == 1
        if is_inh:
            angle = 2*math.pi * (inh_i / max(1,n_inh))
            r = 0.28
            inh_i += 1
        else:
            angle = 2*math.pi * (exc_i / max(1,n_exc))
            r = 0.78
            exc_i += 1
        x = 0.5 + r*0.5*math.cos(angle)
        y = 0.5 + r*0.5*math.sin(angle)
        nodes.append({'i':i,'type':int(trial.neuron_types[i]),'rate':round(rates[i],3),'x':round(x,4),'y':round(y,4)})
    # edges: sample from metadata viz_edges_sample if present
    edges = []
    if trial.metadata and isinstance(trial.metadata.get('viz_edges_sample'), list):
        for e in trial.metadata['viz_edges_sample'][:max_edges]:
            if isinstance(e, (list,tuple)) and len(e)>=2:
                a,b = int(e[0]), int(e[1])
                if 0 <= a < n and 0 <= b < n:
                    edges.append([a,b])
    # fallback random-ish from rates
    if not edges:
        # no edges available; leave empty
        pass
    pop = trial.population_rate_hz.tolist() if hasattr(trial.population_rate_hz,'tolist') else list(trial.population_rate_hz)
    # downsample population rate for plotting
    if len(pop) > 120:
        idx = np.linspace(0, len(pop)-1, 120).astype(int)
        pop = [float(pop[i]) for i in idx]
    else:
        pop = [float(x) for x in pop]
    return {
        'stimulus': stim,
        'condition': condition_name,
        'topology_seed': topology_seed,
        'mapping_seed': mapping_seed,
        'trial_id': trial.trial_id,
        'nodes': nodes,
        'edges': edges,
        'population_rate_hz': pop,
        'mean_firing_rate_hz': [round(r,3) for r in rates],
        'stats': {
            'n_exc': n_exc, 'n_inh': n_inh,
            'n_synapses': int(trial.metadata.get('n_synapses', 0)) if trial.metadata else 0,
            'mean_rate_hz': round(float(np.mean(rates)),3),
            'max_rate_hz': round(float(np.max(rates)) if rates else 0.0,3),
            'total_spikes': int(np.sum(trial.spike_counts)),
            'lfp_mean_mv': round(float(np.mean(trial.lfp_proxy_mv)),4),
        },
        'note': 'Synthetic network snapshot (latest trial). Node color = firing rate; yellow = highly active. Edges sampled.'
    }

def extract_total_activity(obs: Dict[str, Any]) -> np.ndarray:
    rates = np.asarray(obs.get('mean_firing_rate_hz', []), dtype=np.float32).ravel()
    counts = np.asarray(obs.get('spike_counts', []), dtype=np.float32).ravel()
    feats = []
    if rates.size == 0 and counts.size:
        dur_s = max(float(obs.get('duration_ms',1000))/1000.0,1e-9)
        rates = counts / dur_s
    feats.extend([float(np.mean(rates)) if rates.size else 0.0,
                  float(np.std(rates)) if rates.size else 0.0,
                  float(np.max(rates)) if rates.size else 0.0,
                  float(np.sum(counts)) if counts.size else 0.0,
                  float(np.mean(counts>0)) if counts.size else 0.0])
    if 'excitatory_inhibitory_rate_hz' in obs:
        ei = np.asarray(obs['excitatory_inhibitory_rate_hz'], dtype=np.float32).ravel()
        feats.extend([float(ei[0]) if len(ei)>0 else 0.0, float(ei[1]) if len(ei)>1 else 0.0])
    else:
        feats.extend([0.0,0.0])
    if 'population_rate_hz' in obs:
        pr=np.asarray(obs['population_rate_hz'],dtype=np.float32).ravel()
        feats.extend([float(np.mean(pr)) if pr.size else 0.0, float(np.std(pr)) if pr.size else 0.0])
    else:
        feats.extend([0.0,0.0])
    if 'lfp_proxy_mv' in obs:
        lfp=np.asarray(obs['lfp_proxy_mv'],dtype=np.float32).ravel()
        feats.extend([float(np.mean(lfp)) if lfp.size else 0.0, float(np.std(lfp)) if lfp.size else 0.0])
    else:
        feats.extend([0.0,0.0])
    return np.asarray(feats, dtype=np.float32)

def extract_distribution_shape(obs: Dict[str, Any]) -> np.ndarray:
    rates = np.asarray(obs.get('mean_firing_rate_hz', []), dtype=np.float32).ravel()
    counts = np.asarray(obs.get('spike_counts', []), dtype=np.float32).ravel()
    if rates.size == 0 and counts.size:
        dur_s = max(float(obs.get('duration_ms',1000))/1000.0,1e-9)
        rates = counts / dur_s
    if rates.size == 0:
        return np.zeros((25,), dtype=np.float32)
    feats = [float(np.mean(rates)), float(np.std(rates)), float(np.min(rates)), float(np.max(rates)), float(np.median(rates))]
    qs = np.linspace(0,1,10)
    feats.extend([float(v) for v in np.quantile(rates, qs)])
    hist,_ = np.histogram(rates, bins=10, range=(0.0, max(float(np.max(rates)),1.0)))
    hist = hist.astype(np.float32); s=float(hist.sum())
    hist = hist/s if s>0 else hist
    feats.extend([float(v) for v in hist])
    return np.asarray(feats, dtype=np.float32)

def extract_temporal_summary(obs: Dict[str, Any]) -> np.ndarray:
    feats=[]
    if 'population_rate_hz' in obs:
        pr=np.asarray(obs['population_rate_hz'],dtype=np.float32).ravel()
        if pr.size:
            feats.extend([float(np.mean(pr)),float(np.std(pr)),float(np.min(pr)),float(np.max(pr))])
            bins=np.array_split(pr, min(10,len(pr)))
            feats.extend([float(np.mean(b)) for b in bins])
        else:
            feats.extend([0.0]*14)
    else:
        feats.extend([0.0]*14)
    if 'lfp_proxy_mv' in obs:
        lfp=np.asarray(obs['lfp_proxy_mv'],dtype=np.float32).ravel()
        if lfp.size:
            feats.extend([float(np.mean(lfp)),float(np.std(lfp)),float(np.min(lfp)),float(np.max(lfp))])
            bins=np.array_split(lfp, min(10,len(lfp)))
            feats.extend([float(np.mean(b)) for b in bins])
        else:
            feats.extend([0.0]*14)
    else:
        feats.extend([0.0]*14)
    return np.asarray(feats, dtype=np.float32)

FEATURE_EXTRACTORS = {
    'full_population_invariant': lambda obs: extract_observation_features(obs, feature_mode='combined', feature_set='population_invariant'),
    'total_activity': extract_total_activity,
    'distribution_shape': extract_distribution_shape,
    'temporal_summary': extract_temporal_summary,
}


class SimpleSoftmax:
    name='softmax'
    version='0.1.0'
    def __init__(self, lr=0.05, epochs=350, l2=0.01, seed=42):
        self.lr=lr; self.epochs=epochs; self.l2=l2; self.seed=seed
        self.labels=[]; self.label_to_idx={}; self.W=None; self.b=None; self.mean_=None; self.std_=None
    def fit(self, X, labels):
        X=np.asarray(X,dtype=np.float64)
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
        return self
    def predict(self, X):
        X=np.asarray(X,dtype=np.float64)
        if X.ndim==1: X=X.reshape(1,-1)
        Xs=(X-self.mean_)/self.std_
        logits=Xs@self.W+self.b; logits=logits-logits.max(axis=1,keepdims=True)
        P=np.exp(logits); P=P/P.sum(axis=1,keepdims=True)
        idx=np.argmax(P,axis=1)
        return [self.labels[i] for i in idx]


def balanced_accuracy_from_confusion(confusion, labels):
    recalls=[]
    mat=np.asarray(confusion,dtype=np.float64)
    for i in range(len(labels)):
        total=float(mat[i].sum()) if i < mat.shape[0] else 0.0
        tp=float(mat[i,i]) if i < mat.shape[0] and i < mat.shape[1] else 0.0
        recalls.append(tp/total if total>0 else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0


def eval_feature_set(train_obs, train_y, test_obs, test_y, stimuli, seed, extractor_name):
    fn = FEATURE_EXTRACTORS[extractor_name]
    Xtr = np.stack([fn(o) for o in train_obs])
    Xte = np.stack([fn(o) for o in test_obs])
    clf = SimpleSoftmax(lr=0.05, epochs=350, l2=0.01, seed=seed)
    clf.fit(Xtr, train_y)
    preds = clf.predict(Xte)
    m = classification_metrics_with_ci(test_y, preds, stimuli, n_boot=100, confidence=0.95, seed=seed)
    m.pop('predictions', None)
    m['balanced_accuracy'] = balanced_accuracy_from_confusion(m.get('confusion_matrix', []), stimuli)
    m['feature_set'] = extractor_name
    return m


def eval_neuron_index_softmax(train_obs, train_y, test_obs, test_y, stimuli, seed):
    fn = lambda o: extract_observation_features(o, feature_mode='combined', feature_set='neuron_index')
    Xtr = np.stack([fn(o) for o in train_obs])
    Xte = np.stack([fn(o) for o in test_obs])
    clf = SimpleSoftmax(lr=0.05, epochs=350, l2=0.01, seed=seed)
    clf.fit(Xtr, train_y)
    preds = clf.predict(Xte)
    m = classification_metrics_with_ci(test_y, preds, stimuli, n_boot=100, confidence=0.95, seed=seed)
    m.pop('predictions', None)
    m['balanced_accuracy'] = balanced_accuracy_from_confusion(m.get('confusion_matrix', []), stimuli)
    m['feature_set'] = 'neuron_index'
    return m


def input_stats_baseline(stimuli, seed=0):
    # coarse/charfreq/full for a fixed stimulus set
    def stats_vec(s, mode):
        chars=list(s.lower())
        gains=[0.6+0.4*((ord(ch)%10)/10.0) for ch in chars]
        ords=[ord(ch) for ch in chars]
        freq=np.zeros(26)
        for ch in chars:
            if 'a'<=ch<='z': freq[ord(ch)-ord('a')]+=1
        if mode=='coarse':
            return np.array([len(chars),sum(gains),np.mean(gains),np.std(gains),len(set(chars)),np.mean(ords)],dtype=np.float32)
        if mode=='charfreq':
            return np.array([len(chars),sum(gains),np.mean(gains),np.std(gains),len(set(chars)),np.mean(ords)]+freq.tolist(),dtype=np.float32)
        pos=[ord(c) for c in chars]+[0]*8
        return np.array([len(chars),sum(gains),np.mean(gains),np.std(gains),len(set(chars)),np.mean(ords)]+freq.tolist()+pos[:8],dtype=np.float32)
    out={}
    for mode in ['coarse','charfreq','full_order']:
        train_s,train_y,test_s,test_y=[],[],[],[]
        for stim in stimuli:
            for rep in range(20):
                (train_s if rep<12 else test_s).append(stim)
                (train_y if rep<12 else test_y).append(stim)
        Xtr=np.stack([stats_vec(s,mode) for s in train_s]); Xte=np.stack([stats_vec(s,mode) for s in test_s])
        clf=SimpleSoftmax(lr=0.05,epochs=400,l2=0.01,seed=seed); clf.fit(Xtr,train_y)
        preds=clf.predict(Xte)
        out[mode]=float(sum(a==b for a,b in zip(preds,test_y))/len(test_y))
    return out

def generate_topology_dataset(topo_seed, stimuli, trials_per_stim, encoding_mode, mapping_seed, trial_seed_base, condition_name, snapshot_every=50):
    cfg = make_cfg(topo_seed, encoding_mode=encoding_mode, mapping_seed=mapping_seed)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]; meta_list=[]; stim_list=[]
    total = len(stimuli)*trials_per_stim
    count=0
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial_seed = int(trial_seed_base + si*100000 + rep)
            trial_id = f"topo{topo_seed}_ms{mapping_seed}_s{si}_r{rep}"
            trial = sim.run_trial(stim, trial_id, trial_seed=trial_seed)
            obs = export_observation(trial, 'extracellular_sim')
            for f in FORBIDDEN_FIELDS:
                if f in obs:
                    raise RuntimeError(f'LEAK: {f}')
            obs['trial_id']=trial_id
            obs_list.append(obs); y_list.append(stim); stim_list.append(stim)
            meta_list.append({'trial_id':trial_id,'stimulus':stim,'trial_seed':trial_seed,'topology_seed':topo_seed,'mapping_seed':mapping_seed,'encoding_mode':encoding_mode})
            count += 1
            state['trials_completed'] += 1
            # brain snapshot occasionally
            if count % snapshot_every == 0 or (si==0 and rep==0):
                try:
                    state['brain'] = brain_snapshot_from_trial(trial, condition_name, topo_seed, mapping_seed, stim)
                except Exception as e:
                    log(f'brain snapshot error: {e}')
            if count % 25 == 0:
                state['current_step'] = f'{condition_name} | topo {topo_seed} | stim {stim} ({count}/{total} this topology)'
                save_status()
    return obs_list,y_list,meta_list,stim_list


def split_indices(labels, stimuli, train_frac=0.6, val_frac=0.2):
    by={s:[] for s in stimuli}
    for i,y in enumerate(labels): by.setdefault(y,[]).append(i)
    tr,va,te=[],[],[]
    for s in stimuli:
        idxs=by.get(s,[])
        n=len(idxs)
        ntr=max(1,int(round(n*train_frac)))
        nva=max(1,int(round(n*val_frac)))
        nte=n-ntr-nva
        if nte<=0:
            nte=1
            if nva>1: nva-=1
            elif ntr>1: ntr-=1
        tr.extend(idxs[:ntr]); va.extend(idxs[ntr:ntr+nva]); te.extend(idxs[ntr+nva:ntr+nva+nte])
    return sorted(tr),sorted(va),sorted(te)


def sub(obs,y,meta,stims,idxs):
    return [obs[i] for i in idxs],[y[i] for i in idxs],[meta[i] for i in idxs],[stims[i] for i in idxs]


def merge(topo_ds, idxs):
    o,y,m,s=[],[],[],[]
    for i in idxs:
        o+=topo_ds[i]['obs']; y+=topo_ds[i]['labels']; m+=topo_ds[i]['meta']; s+=topo_ds[i]['stimuli']
    return o,y,m,s


def run_combo(combo, seed0):
    name = combo['name']
    enc = combo['encoding_mode']
    stimuli = STIMULUS_SETS[combo['set']]
    log(f'START combo: {name}')
    state['current_step'] = f'Starting {name}'
    save_status()

    # input stats baseline (once)
    inp = input_stats_baseline(stimuli, seed=seed0)

    run_results=[]
    for run_i in range(N_RUNS):
        run_seed = seed0 + run_i*100000
        log(f'  {name} run {run_i+1}/{N_RUNS}')
        state['current_step'] = f'{name} — run {run_i+1}/{N_RUNS}'
        save_status()

        if enc == 'fixed_global':
            run_mapping_seed = 0
        elif enc == 'run_randomized_shared':
            run_mapping_seed = run_seed + 77777
        else:
            run_mapping_seed = None

        topo_ds=[]
        for topo_i in range(N_TOPOLOGIES):
            topo_seed = run_seed + topo_i*1000 + 1
            mapping_seed = (run_seed + 50000 + topo_i*997) if enc == 'topology_randomized' else run_mapping_seed
            obs,labels,meta,stims = generate_topology_dataset(
                topo_seed, stimuli, TRIALS_PER_STIM, enc, int(mapping_seed),
                trial_seed_base=run_seed + topo_i*1000000, condition_name=name,
                snapshot_every=60)
            topo_ds.append({'obs':obs,'labels':labels,'meta':meta,'stimuli':stims,'topology_seed':topo_seed,'mapping_seed':int(mapping_seed)})

        train_idx=list(range(0,N_TRAIN))
        val_idx=list(range(N_TRAIN,N_TRAIN+N_VAL))
        test_idx=list(range(N_TRAIN+N_VAL,N_TOPOLOGIES))
        if not test_idx: test_idx=[val_idx.pop()]

        tr_o,tr_y,tr_m,tr_s = merge(topo_ds, train_idx)
        va_o,va_y,va_m,va_s = merge(topo_ds, val_idx)
        te_o,te_y,te_m,te_s = merge(topo_ds, test_idx)

        # safety
        train_ids=set(x['trial_id'] for x in tr_m); test_ids=set(x['trial_id'] for x in te_m)
        assert train_ids.isdisjoint(test_ids)

        # evaluate
        metrics = {}
        # neuron-index
        m = eval_neuron_index_softmax(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+1)
        metrics['neuron_index_softmax'] = {'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'n':m['n']}
        # pop-inv full
        m = eval_feature_set(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+2,extractor_name='full_population_invariant')
        metrics['popinv_full_softmax'] = {'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'n':m['n']}
        # decomposition
        m = eval_feature_set(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+3,extractor_name='total_activity')
        metrics['popinv_total_activity_softmax'] = {'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'n':m['n']}
        m = eval_feature_set(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+4,extractor_name='distribution_shape')
        metrics['popinv_distribution_shape_softmax'] = {'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'n':m['n']}
        m = eval_feature_set(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+5,extractor_name='temporal_summary')
        metrics['popinv_temporal_summary_softmax'] = {'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy'],'n':m['n']}

        run_results.append({
            'run_index': run_i,
            'run_seed': run_seed,
            'mapping_seed': run_mapping_seed,
            'topology_seeds': [t['topology_seed'] for t in topo_ds],
            'mapping_seeds': [t['mapping_seed'] for t in topo_ds],
            'n_train': len(tr_y), 'n_val': len(va_y), 'n_test': len(te_y),
            'metrics': metrics,
        })

        # update matrix row
        row = next(r for r in state['matrix'] if r['name']==name)
        row['runs_completed'] = run_i+1
        row['status'] = 'running'
        accs=[rr['metrics']['popinv_full_softmax']['accuracy'] for rr in run_results]
        naccs=[rr['metrics']['neuron_index_softmax']['accuracy'] for rr in run_results]
        row['popinv_softmax_mean']=float(np.mean(accs))
        row['popinv_softmax_std']=float(np.std(accs))
        row['neuron_softmax_mean']=float(np.mean(naccs))
        row['neuron_softmax_std']=float(np.std(naccs))
        row['input_stats_coarse']=inp['coarse']
        row['note']=f"last run pop-inv={accs[-1]:.3f}"
        state['details'][name] = {
            'per_run_popinv_full': accs,
            'per_run_neuron_index': naccs,
            'per_run_total_activity': [rr['metrics']['popinv_total_activity_softmax']['accuracy'] for rr in run_results],
            'per_run_distribution_shape': [rr['metrics']['popinv_distribution_shape_softmax']['accuracy'] for rr in run_results],
            'per_run_temporal_summary': [rr['metrics']['popinv_temporal_summary_softmax']['accuracy'] for rr in run_results],
            'n_test_per_run': run_results[-1]['n_test'],
        }
        state['progress']['completed_steps'] += 1
        log(f'  {name} run {run_i+1}/{N_RUNS} done: popinv={accs[-1]:.3f} neuron={naccs[-1]:.3f}')
        save_status()

    # finalize row
    row = next(r for r in state['matrix'] if r['name']==name)
    row['status']='completed'
    accs=[rr['metrics']['popinv_full_softmax']['accuracy'] for rr in run_results]
    naccs=[rr['metrics']['neuron_index_softmax']['accuracy'] for rr in run_results]
    row['popinv_softmax_mean']=float(np.mean(accs))
    row['popinv_softmax_std']=float(np.std(accs))
    row['neuron_softmax_mean']=float(np.mean(naccs))
    row['neuron_softmax_std']=float(np.std(naccs))
    row['note']=f"done ({N_RUNS} runs)"
    save_status()

    return {
        'combo': combo,
        'stimuli': stimuli,
        'n_runs': N_RUNS,
        'n_topologies': N_TOPOLOGIES,
        'n_train_topologies': N_TRAIN,
        'n_val_topologies': N_VAL,
        'n_test_topologies': N_TOPOLOGIES-N_TRAIN-N_VAL,
        'trials_per_stim_per_topology': TRIALS_PER_STIM,
        'input_stats_baseline': inp,
        'runs': run_results,
        'aggregate': {
            'popinv_full_softmax_mean': float(np.mean([r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results])),
            'popinv_full_softmax_std': float(np.std([r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results])),
            'neuron_index_softmax_mean': float(np.mean([r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results])),
            'neuron_index_softmax_std': float(np.std([r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results])),
            'total_activity_softmax_mean': float(np.mean([r['metrics']['popinv_total_activity_softmax']['accuracy'] for r in run_results])),
            'total_activity_softmax_std': float(np.std([r['metrics']['popinv_total_activity_softmax']['accuracy'] for r in run_results])),
            'distribution_shape_softmax_mean': float(np.mean([r['metrics']['popinv_distribution_shape_softmax']['accuracy'] for r in run_results])),
            'distribution_shape_softmax_std': float(np.std([r['metrics']['popinv_distribution_shape_softmax']['accuracy'] for r in run_results])),
            'temporal_summary_softmax_mean': float(np.mean([r['metrics']['popinv_temporal_summary_softmax']['accuracy'] for r in run_results])),
            'temporal_summary_softmax_std': float(np.std([r['metrics']['popinv_temporal_summary_softmax']['accuracy'] for r in run_results])),
            'per_run_popinv_full': [r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results],
            'per_run_neuron_index': [r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results],
        }
    }

def shuffled_label_control():
    # S2a Condition C-like data, shuffled labels
    log('START shuffled-label control (S2a, pop-inv)')
    state['current_step'] = 'Shuffled-label control'
    save_status()
    stimuli = STIMULUS_SETS['S2a_opst_anagram']
    cfg = make_cfg(99000, encoding_mode='topology_randomized', mapping_seed=99000)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]
    for si, stim in enumerate(stimuli):
        for rep in range(20):
            trial = sim.run_trial(stim, f'shuf_{si}_{rep}', trial_seed=99000+si*1000+rep)
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'shuf_{si}_{rep}'
            obs_list.append(o); y_list.append(stim)
            state['trials_completed'] += 1
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items):
            (train_o if i<12 else test_o).append(o); (train_y if i<12 else test_y).append(y)
    fn = FEATURE_EXTRACTORS['full_population_invariant']
    Xte=np.stack([fn(o) for o in test_o]); Xtr_base=np.stack([fn(o) for o in train_o])
    accs=[]
    for i in range(100):
        shuffled=list(train_y); np.random.default_rng(99000+i).shuffle(shuffled)
        clf=SimpleSoftmax(lr=0.05,epochs=200,l2=0.01,seed=99000+i)
        clf.fit(Xtr_base,shuffled)
        preds=clf.predict(Xte)
        accs.append(float(sum(a==b for a,b in zip(preds,test_y))/len(test_y)))
    accs=np.array(accs)
    out={'n_repetitions':100,'chance':0.1,'mean_accuracy':float(np.mean(accs)),'std':float(np.std(accs)),'p95':float(np.quantile(accs,0.95)),'max':float(np.max(accs))}
    log(f"Shuffled-label control: mean={out['mean_accuracy']:.3f} chance=0.1")
    return out


def main():
    try:
        log('Phase 13 live run started')
        log(f'Combos={len(COMBOS)} runs_per_combo={N_RUNS} topologies_per_run={N_TOPOLOGIES} trials_per_stim={TRIALS_PER_STIM}')
        state['status']='running'
        state['details']['config'] = {
            'n_runs':N_RUNS,'n_topologies':N_TOPOLOGIES,'train':N_TRAIN,'val':N_VAL,'test':N_TOPOLOGIES-N_TRAIN-N_VAL,
            'trials_per_stim':TRIALS_PER_STIM,'stimulus_sets':{k:v for k,v in STIMULUS_SETS.items()}
        }
        save_status()

        all_results=[]
        seeds = [1000,2000,3000,4000,5000]
        for combo,seed0 in zip(COMBOS,seeds):
            res = run_combo(combo, seed0)
            all_results.append(res)
            jdump('PHASE13_RESULTS_PARTIAL.json', {'results':all_results})

        # controls
        row = {'name':'Shuffled-label control (S2a C pop-inv)','status':'running','runs_completed':0,'runs_total':1,
               'popinv_softmax_mean':None,'popinv_softmax_std':None,'neuron_softmax_mean':None,'neuron_softmax_std':None,
               'input_stats_coarse':0.1,'note':'running'}
        state['matrix'].append(row)
        save_status()
        ctrl = shuffled_label_control()
        row['status']='completed'; row['runs_completed']=1; row['popinv_softmax_mean']=ctrl['mean_accuracy']; row['popinv_softmax_std']=ctrl['std']; row['note']=f"mean={ctrl['mean_accuracy']:.3f} (chance 0.1)"
        save_status()

        # final summary
        summary = {
            'completed_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'elapsed_seconds': round(time.time()-start_time,2),
            'config': state['details']['config'],
            'combos': [
                {
                    'name': r['combo']['name'],
                    'stimulus_set': r['combo']['set'],
                    'condition': r['combo']['condition'],
                    'input_stats_baseline': r['input_stats_baseline'],
                    'aggregate': r['aggregate'],
                } for r in all_results
            ],
            'shuffled_label_control': ctrl,
            'notes': [
                'Wider than Phase 12: 8 runs, 8 topologies/run (5 train,1 val,2 test), 15 trials/stim, 3 anagram families + length-matched reference.',
                'Logical controls: anagram sets have identical coarse/charfreq stats (baselines at chance); order differs. Condition A reference included. Neuron-index vs population-invariant compared. Feature decomposition included.',
                'No per-trial raw prediction dump saved; per-run aggregates saved. Deterministic seeds in config.',
                'Synthetic simulator only. Not real brain/EEG, not mind-reading.'
            ]
        }
        jdump('PHASE13_RESULTS.json', summary)
        jdump('PHASE13_FULL_RESULTS.json', {'summary':summary,'results':all_results})

        state['status']='completed'
        state['current_step']='Completed'
        state['details']['final_summary'] = summary['combos']
        state['details']['shuffled_label_control'] = ctrl
        log(f"ALL DONE in {summary['elapsed_seconds']}s")
        save_status()
    except Exception as e:
        tb = traceback.format_exc()
        log(f'ERROR: {e}')
        log(tb[-1000:])
        state['status']='error'
        state['current_step']=f'Error: {e}'
        state['details']['error']=str(e)
        save_status()
        raise

if __name__ == '__main__':
    main()
