from __future__ import annotations
import json, time, math, traceback, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import NetworkConfig, StimulusConfig, Simulator
from neurocore.observation_gateway.gateway import export_observation, FORBIDDEN_FIELDS
from neurocore.evaluation.metrics import classification_metrics_with_ci
from neurocore.decoder.base import extract_observation_features

ART = ROOT / 'artifacts' / 'phase13_live'  # dashboard-compatible
ART.mkdir(parents=True, exist_ok=True)
STATUS = ART / 'status.json'

STIMULUS_SETS = {
    'S_boundary_order_swap': [
        "the teacher praised the student today",
        "the student praised the teacher today",
        "the mother called the doctor quickly",
        "the doctor called the mother quickly",
        "the dog chased the cat outside",
        "the cat chased the dog outside",
        "the driver helped the worker calmly",
        "the worker helped the driver calmly",
        "the farmer watched the neighbor closely",
        "the neighbor watched the farmer closely",
    ],
    'S_boundary_negation': [
        "the cat can see the bird",
        "the cat can not see the bird",
        "the dog will find the ball",
        "the dog will not find the ball",
        "the child can hear the music",
        "the child can not hear the music",
        "the man will open the door",
        "the man will not open the door",
        "the girl can read the book",
        "the girl can not read the book",
    ],
    'S_boundary_question_statement': [
        "the cat is sleeping on the bed",
        "is the cat sleeping on the bed",
        "the dog is running in the yard",
        "is the dog running in the yard",
        "the bird is flying over the tree",
        "is the bird flying over the tree",
        "the fish is swimming in the pond",
        "is the fish swimming in the pond",
        "the boy is playing with the ball",
        "is the boy playing with the ball",
    ],
    'S_boundary_tense': [
        "the woman walks to the market",
        "the woman walked to the market",
        "the man cooks the evening meal",
        "the man cooked the evening meal",
        "the child plays in the garden",
        "the child played in the garden",
        "the bird sings in the morning",
        "the bird sang in the morning",
        "the teacher reads the long story",
        "the teacher read the long story",
    ],
    'S_boundary_length': [
        "cats sleep",
        "dogs run",
        "birds fly",
        "fish swim",
        "trees grow",
        "the small brown cat sleeps quietly on the soft bed",
        "the large black dog runs quickly in the wide park",
        "the bright blue bird flies freely over the tall tree",
        "the little red fish swims slowly in the deep pond",
        "the young green tree grows strongly in the warm sun",
    ],
}

COMBOS = [
    {'name':'S_boundary_order_swap / C_topology_randomized', 'set':'S_boundary_order_swap', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S_boundary_negation / C_topology_randomized', 'set':'S_boundary_negation', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S_boundary_question_statement / C_topology_randomized', 'set':'S_boundary_question_statement', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S_boundary_tense / C_topology_randomized', 'set':'S_boundary_tense', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S_boundary_length / C_topology_randomized', 'set':'S_boundary_length', 'condition':'C_topology_randomized', 'encoding_mode':'topology_randomized'},
    {'name':'S_boundary_order_swap / A_fixed_global (reference)', 'set':'S_boundary_order_swap', 'condition':'A_fixed_global', 'encoding_mode':'fixed_global'},
]

N_RUNS = 6
N_TOPOLOGIES = 8  # 5 train, 1 val, 2 test
N_TRAIN = 5
N_VAL = 1
TRIALS_PER_STIM = 10
DT_MS = 1.0
DURATION_MS = 600  # longer for longer sentences
STIM_ONSET_MS = 50
STIM_PULSE_WIDTH_MS = 20
STIM_GAP_MS = 12
BASELINE_WINDOW = (0, 50)
RESPONSE_WINDOW = (50, 400)

start_time = time.time()
state = {
    'title': 'NeuroCore — 3D Brain / Bigger Boundary Sentence Test',
    'subtitle': 'Bigger boundary/broader sentence test: order-swap, negation, question/statement, tense, length boundaries. Live 3D brain + full impulse graphs.',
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
    'params': {
        'dt_ms': DT_MS,
        'sample_rate_hz': int(1000/DT_MS),
        'duration_ms': DURATION_MS,
        'baseline_window_ms': f'{BASELINE_WINDOW[0]}-{BASELINE_WINDOW[1]}',
        'stimulus_window_ms': f'{STIM_ONSET_MS}ms onset, {STIM_PULSE_WIDTH_MS}ms pulse/char, {STIM_GAP_MS}ms gap',
        'response_window_ms': f'{RESPONSE_WINDOW[0]}-{RESPONSE_WINDOW[1]}',
        'epoch_window_ms': f'0-{DURATION_MS}',
        'model': 'LIF spiking network (synthetic)',
        'n_exc': 80, 'n_inh': 20,
        'stimulus_onset_ms': STIM_ONSET_MS,
        'stimulus_pulse_width_ms': STIM_PULSE_WIDTH_MS,
        'stimulus_gap_ms': STIM_GAP_MS,
    },
    'graphs': {'impulses': [], 'lfps': [], 'feature_decomposition': None, 'accuracy_by_test': None, 'band_power': None, 'param_table': []},
}

for c in COMBOS:
    state['matrix'].append({
        'name': c['name'], 'status': 'pending', 'runs_completed': 0, 'runs_total': N_RUNS,
        'popinv_softmax_mean': None, 'popinv_softmax_std': None,
        'neuron_softmax_mean': None, 'neuron_softmax_std': None,
        'input_stats_coarse': None, 'note': ''
    })

def log(msg):
    ts = time.strftime('%H:%M:%S', time.gmtime())
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    state['log'].append(line)
    state['log'] = state['log'][-500:]

def save_status():
    state['updated_at_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    state['elapsed_seconds'] = round(time.time() - start_time, 2)
    done = state['progress']['completed_steps']; total = state['progress']['total_steps']
    state['progress']['percent'] = round((done / total * 100) if total else 0.0, 2)
    if 0 < done < total:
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

def make_cfg(seed, *, encoding_mode='fixed_global', mapping_seed=0):
    stim = StimulusConfig(encoding_mode=encoding_mode, mapping_seed=int(mapping_seed),
                          pulse_width_ms=STIM_PULSE_WIDTH_MS)
    return NetworkConfig(n_excitatory=80, n_inhibitory=20, duration_ms=DURATION_MS, dt_ms=DT_MS,
                         seed=seed, model='lif', noise_std_mv=0.8, stimulus=stim)

def calc_band_power(signal, dt_ms):
    x = np.asarray(signal, dtype=np.float64)
    if len(x) < 8: return {'delta':0,'theta':0,'alpha':0,'beta':0,'gamma':0}
    x = x - np.mean(x)
    fs = 1000.0 / dt_ms
    freqs = np.fft.rfftfreq(len(x), d=dt_ms/1000.0)
    psd = np.abs(np.fft.rfft(x))**2
    def bp(lo,hi):
        m = (freqs>=lo) & (freqs<hi)
        return float(np.sum(psd[m]))
    bands = {'delta':bp(0.5,4),'theta':bp(4,8),'alpha':bp(8,13),'beta':bp(13,30),'gamma':bp(30,min(80,fs/2))}
    total = sum(bands.values()) or 1.0
    return {k: float(v/total) for k,v in bands.items()}

def calc_peak_latency(pop_rate, dt_ms, baseline_ms=50):
    x = np.asarray(pop_rate, dtype=np.float64)
    base_n = max(1, int(baseline_ms/dt_ms))
    base = float(np.mean(x[:base_n]))
    post = x[base_n:] if len(x) > base_n else x
    if len(post)==0: return 0.0, base
    idx = int(np.argmax(post))
    return float(base_n*dt_ms + idx*dt_ms), base

def extra_signal_metrics(trial):
    pop = np.asarray(trial.population_rate_hz, dtype=np.float64)
    dt = float(trial.dt_ms)
    base_n = max(1, int(STIM_ONSET_MS/dt))
    base = pop[:base_n]
    resp = pop[base_n:min(len(pop), base_n+int(350/dt))]
    base_mean = float(np.mean(base)) if len(base) else 0.0
    base_std = float(np.std(base)) if len(base) else 1.0
    resp_mean = float(np.mean(resp)) if len(resp) else base_mean
    resp_peak = float(np.max(resp)) if len(resp) else base_mean
    peak_latency, _ = calc_peak_latency(pop, dt, baseline_ms=STIM_ONSET_MS)
    # rise time: baseline crossing to peak (rough)
    rise_ms = None
    if len(resp) > 2:
        thresh = base_mean + 0.2*(resp_peak-base_mean)
        above = np.where(resp >= thresh)[0]
        if len(above)>0:
            rise_ms = float(above[0]*dt)
    # decay half-time after peak
    decay_ms = None
    if len(resp) > 2:
        peak_i = int(np.argmax(resp))
        after = resp[peak_i:]
        half = base_mean + 0.5*(resp_peak-base_mean)
        below = np.where(after <= half)[0]
        if len(below)>0:
            decay_ms = float(below[0]*dt)
    # Fano-like across neurons (spike count variability / mean)
    counts = np.asarray(trial.spike_counts, dtype=np.float64)
    mean_c = float(np.mean(counts)); var_c = float(np.var(counts))
    fano = float(var_c/mean_c) if mean_c > 1e-9 else 0.0
    cv = float(np.std(counts)/(mean_c+1e-9))
    return {
        'peak_latency_ms': round(peak_latency,2),
        'response_mean_hz': round(resp_mean,3),
        'response_peak_hz': round(resp_peak,3),
        'baseline_mean_hz': round(base_mean,3),
        'response_minus_baseline_hz': round(resp_mean-base_mean,3),
        'snr_like': round((resp_mean-base_mean)/(base_std or 1.0),4),
        'rise_time_ms': None if rise_ms is None else round(rise_ms,2),
        'decay_half_ms': None if decay_ms is None else round(decay_ms,2),
        'fano_like': round(fano,4),
        'spike_count_cv': round(cv,4),
    }

def brain_snapshot_from_trial(trial, condition_name, topology_seed, mapping_seed, stim):
    rates = []
    for times in trial.spike_times_ms:
        rates.append(float(len(times) / max(trial.duration_ms/1000.0, 1e-9)))
    n = trial.n_neurons
    nodes = []
    exc_i=0; inh_i=0
    n_exc = int(np.sum(trial.neuron_types==0)); n_inh = int(np.sum(trial.neuron_types==1))
    for i in range(n):
        is_inh = int(trial.neuron_types[i])==1
        if is_inh:
            angle = 2*math.pi*(inh_i/max(1,n_inh)); r=0.28; inh_i+=1
        else:
            angle = 2*math.pi*(exc_i/max(1,n_exc)); r=0.78; exc_i+=1
        x=0.5 + r*0.5*math.cos(angle); y=0.5 + r*0.5*math.sin(angle)
        nodes.append({'i':i,'type':int(trial.neuron_types[i]),'rate':round(rates[i],3),'x':round(x,4),'y':round(y,4)})
    edges=[]
    if trial.metadata and isinstance(trial.metadata.get('viz_edges_sample'), list):
        for e in trial.metadata['viz_edges_sample'][:250]:
            if isinstance(e,(list,tuple)) and len(e)>=2:
                a,b=int(e[0]),int(e[1])
                if 0<=a<n and 0<=b<n: edges.append([a,b])
    pop = trial.population_rate_hz.tolist() if hasattr(trial.population_rate_hz,'tolist') else list(trial.population_rate_hz)
    if len(pop)>220:
        idx=np.linspace(0,len(pop)-1,220).astype(int); pop=[float(pop[i]) for i in idx]
    else:
        pop=[float(x) for x in pop]
    lfp = trial.lfp_proxy_mv.tolist() if hasattr(trial.lfp_proxy_mv,'tolist') else list(trial.lfp_proxy_mv)
    if len(lfp)>220:
        idx=np.linspace(0,len(lfp)-1,220).astype(int); lfp=[float(lfp[i]) for i in idx]
    else:
        lfp=[float(x) for x in lfp]
    extra = extra_signal_metrics(trial)
    return {
        'stimulus': stim, 'condition': condition_name, 'topology_seed': topology_seed, 'mapping_seed': mapping_seed,
        'trial_id': trial.trial_id,
        'nodes': nodes, 'edges': edges,
        'population_rate_hz': pop, 'lfp_proxy_mv': lfp,
        'mean_firing_rate_hz': [round(r,3) for r in rates],
        'params': state['params'],
        'stats': {
            'n_exc':n_exc,'n_inh':n_inh,'n_synapses':int(trial.metadata.get('n_synapses',0)) if trial.metadata else 0,
            'mean_rate_hz': round(float(np.mean(rates)),3), 'max_rate_hz': round(float(np.max(rates)) if rates else 0.0,3),
            'total_spikes': int(np.sum(trial.spike_counts)), 'lfp_mean_mv': round(float(np.mean(trial.lfp_proxy_mv)),4),
            'lfp_std_mv': round(float(np.std(trial.lfp_proxy_mv)),4),
            **extra,
        },
        'note': 'Synthetic 3D-mapped brain snapshot from latest sentence trial. Not real brain/EEG.'
    }

def extract_total_activity(obs):
    rates=np.asarray(obs.get('mean_firing_rate_hz',[]),dtype=np.float32).ravel()
    counts=np.asarray(obs.get('spike_counts',[]),dtype=np.float32).ravel()
    if rates.size==0 and counts.size: rates=counts/max(float(obs.get('duration_ms',1000))/1000.0,1e-9)
    feats=[float(np.mean(rates)) if rates.size else 0.0,float(np.std(rates)) if rates.size else 0.0,float(np.max(rates)) if rates.size else 0.0,float(np.sum(counts)) if counts.size else 0.0,float(np.mean(counts>0)) if counts.size else 0.0]
    ei=np.asarray(obs.get('excitatory_inhibitory_rate_hz',[0,0]),dtype=np.float32).ravel()
    feats.extend([float(ei[0]) if len(ei)>0 else 0.0,float(ei[1]) if len(ei)>1 else 0.0])
    pr=np.asarray(obs.get('population_rate_hz',[]),dtype=np.float32).ravel(); feats.extend([float(np.mean(pr)) if pr.size else 0.0,float(np.std(pr)) if pr.size else 0.0])
    lfp=np.asarray(obs.get('lfp_proxy_mv',[]),dtype=np.float32).ravel(); feats.extend([float(np.mean(lfp)) if lfp.size else 0.0,float(np.std(lfp)) if lfp.size else 0.0])
    return np.asarray(feats,dtype=np.float32)

def extract_distribution_shape(obs):
    rates=np.asarray(obs.get('mean_firing_rate_hz',[]),dtype=np.float32).ravel()
    counts=np.asarray(obs.get('spike_counts',[]),dtype=np.float32).ravel()
    if rates.size==0 and counts.size: rates=counts/max(float(obs.get('duration_ms',1000))/1000.0,1e-9)
    if rates.size==0: return np.zeros((25,),dtype=np.float32)
    feats=[float(np.mean(rates)),float(np.std(rates)),float(np.min(rates)),float(np.max(rates)),float(np.median(rates))]
    feats.extend([float(v) for v in np.quantile(rates,np.linspace(0,1,10))])
    hist,_=np.histogram(rates,bins=10,range=(0.0,max(float(np.max(rates)),1.0))); hist=hist.astype(np.float32); s=float(hist.sum())
    feats.extend([float(v) for v in (hist/s if s>0 else hist)])
    return np.asarray(feats,dtype=np.float32)

def extract_temporal_summary(obs):
    feats=[]
    for key in ['population_rate_hz','lfp_proxy_mv']:
        arr=np.asarray(obs.get(key,[]),dtype=np.float32).ravel()
        if arr.size:
            feats.extend([float(np.mean(arr)),float(np.std(arr)),float(np.min(arr)),float(np.max(arr))])
            for b in np.array_split(arr,min(10,len(arr))): feats.append(float(np.mean(b)))
        else:
            feats.extend([0.0]*14)
    return np.asarray(feats,dtype=np.float32)

FEATURE_EXTRACTORS = {
    'full_population_invariant': lambda obs: extract_observation_features(obs, feature_mode='combined', feature_set='population_invariant'),
    'total_activity': extract_total_activity,
    'distribution_shape': extract_distribution_shape,
    'temporal_summary': extract_temporal_summary,
}

class SimpleSoftmax:
    def __init__(self, lr=0.05, epochs=350, l2=0.01, seed=42):
        self.lr=lr; self.epochs=epochs; self.l2=l2; self.seed=seed
    def fit(self, X, labels):
        X=np.asarray(X,dtype=np.float64); self.mean_=X.mean(axis=0); self.std_=X.std(axis=0); self.std_=np.where(self.std_<1e-6,1.0,self.std_)
        Xs=(X-self.mean_)/self.std_; self.labels=sorted(list(set(labels))); self.l2i={l:i for i,l in enumerate(self.labels)}
        y=np.array([self.l2i[l] for l in labels],dtype=np.int64); n,d=Xs.shape; k=len(self.labels); rng=np.random.default_rng(self.seed)
        self.W=rng.normal(0,0.01,size=(d,k)); self.b=np.zeros((k,),dtype=np.float64); Y=np.zeros((n,k)); Y[np.arange(n),y]=1.0
        for _ in range(self.epochs):
            logits=Xs@self.W+self.b; logits=logits-logits.max(axis=1,keepdims=True); P=np.exp(logits); P=P/P.sum(axis=1,keepdims=True)
            grad=(P-Y)/n; self.W -= self.lr*(Xs.T@grad + self.l2*self.W); self.b -= self.lr*grad.mean(axis=0)
        return self
    def predict(self, X):
        X=np.asarray(X,dtype=np.float64)
        if X.ndim==1: X=X.reshape(1,-1)
        Xs=(X-self.mean_)/self.std_; logits=Xs@self.W+self.b; logits=logits-logits.max(axis=1,keepdims=True)
        P=np.exp(logits); P=P/P.sum(axis=1,keepdims=True); return [self.labels[i] for i in np.argmax(P,axis=1)]

def balanced_accuracy_from_confusion(confusion, labels):
    mat=np.asarray(confusion,dtype=np.float64); recalls=[]
    for i in range(len(labels)):
        total=float(mat[i].sum()) if i<mat.shape[0] else 0.0
        tp=float(mat[i,i]) if i<mat.shape[0] and i<mat.shape[1] else 0.0
        recalls.append(tp/total if total>0 else 0.0)
    return float(np.mean(recalls)) if recalls else 0.0

def eval_features(train_obs,train_y,test_obs,test_y,stimuli,seed,extractor_name):
    fn=FEATURE_EXTRACTORS[extractor_name]
    Xtr=np.stack([fn(o) for o in train_obs]); Xte=np.stack([fn(o) for o in test_obs])
    clf=SimpleSoftmax(lr=0.05,epochs=350,l2=0.01,seed=seed); clf.fit(Xtr,train_y)
    preds=clf.predict(Xte)
    m=classification_metrics_with_ci(test_y,preds,stimuli,n_boot=100,confidence=0.95,seed=seed)
    m.pop('predictions',None); m['balanced_accuracy']=balanced_accuracy_from_confusion(m.get('confusion_matrix',[]),stimuli)
    return m

def eval_neuron_index(train_obs,train_y,test_obs,test_y,stimuli,seed):
    fn=lambda o: extract_observation_features(o, feature_mode='combined', feature_set='neuron_index')
    Xtr=np.stack([fn(o) for o in train_obs]); Xte=np.stack([fn(o) for o in test_obs])
    clf=SimpleSoftmax(lr=0.05,epochs=350,l2=0.01,seed=seed); clf.fit(Xtr,train_y)
    preds=clf.predict(Xte)
    m=classification_metrics_with_ci(test_y,preds,stimuli,n_boot=100,confidence=0.95,seed=seed)
    m.pop('predictions',None); m['balanced_accuracy']=balanced_accuracy_from_confusion(m.get('confusion_matrix',[]),stimuli)
    return m

def input_stats_baseline(stimuli, seed=0):
    def vec(s,mode):
        chars=list(s.lower()); gains=[0.6+0.4*((ord(ch)%10)/10.0) for ch in chars]; ords=[ord(ch) for ch in chars]
        freq=np.zeros(26)
        for ch in chars:
            if 'a'<=ch<='z': freq[ord(ch)-ord('a')]+=1
        base=[len(chars),sum(gains),np.mean(gains),np.std(gains),len(set(chars)),np.mean(ords)]
        if mode=='coarse': return np.array(base,dtype=np.float32)
        if mode=='charfreq': return np.array(base+freq.tolist(),dtype=np.float32)
        pos=[ord(c) for c in chars]+[0]*160
        return np.array(base+freq.tolist()+pos[:160],dtype=np.float32)
    out={}
    for mode in ['coarse','charfreq','full_order']:
        tr_s,tr_y,te_s,te_y=[],[],[],[]
        for stim in stimuli:
            for rep in range(20):
                (tr_s if rep<12 else te_s).append(stim); (tr_y if rep<12 else te_y).append(stim)
        Xtr=np.stack([vec(s,mode) for s in tr_s]); Xte=np.stack([vec(s,mode) for s in te_s])
        clf=SimpleSoftmax(lr=0.05,epochs=400,l2=0.01,seed=seed); clf.fit(Xtr,tr_y)
        preds=clf.predict(Xte)
        out[mode]=float(sum(a==b for a,b in zip(preds,te_y))/len(te_y))
    return out

def generate_topology_dataset(topo_seed, stimuli, trials_per_stim, encoding_mode, mapping_seed, trial_seed_base, condition_name, snapshot_every=40):
    cfg = make_cfg(topo_seed, encoding_mode=encoding_mode, mapping_seed=mapping_seed)
    sim = Simulator(cfg)
    obs_list=[]; y_list=[]; meta_list=[]; stim_list=[]; last_trial=None; last_stim=None
    total=len(stimuli)*trials_per_stim; count=0
    for si, stim in enumerate(stimuli):
        for rep in range(trials_per_stim):
            trial_seed=int(trial_seed_base + si*100000 + rep)
            trial_id=f"topo{topo_seed}_ms{mapping_seed}_s{si}_r{rep}"
            trial=sim.run_trial(stim, trial_id, trial_seed=trial_seed)
            obs=export_observation(trial,'extracellular_sim')
            for f in FORBIDDEN_FIELDS:
                if f in obs: raise RuntimeError(f'LEAK {f}')
            obs['trial_id']=trial_id
            obs_list.append(obs); y_list.append(stim); stim_list.append(stim)
            meta_list.append({'trial_id':trial_id,'stimulus':stim,'trial_seed':trial_seed,'topology_seed':topo_seed,'mapping_seed':mapping_seed,'encoding_mode':encoding_mode})
            last_trial=trial; last_stim=stim
            count+=1; state['trials_completed']+=1
            if count % snapshot_every == 0 or (si==0 and rep==0):
                try:
                    state['brain']=brain_snapshot_from_trial(trial, condition_name, topo_seed, mapping_seed, stim)
                except Exception as e:
                    log(f'brain snapshot error: {e}')
            if count % 20 == 0:
                state['current_step']=f'{condition_name} | topo {topo_seed} | "{stim[:45]}" ({count}/{total})'
                save_status()
    return obs_list,y_list,meta_list,stim_list,last_trial,last_stim

def split_indices(labels, stimuli, train_frac=0.6, val_frac=0.2):
    by={s:[] for s in stimuli}
    for i,y in enumerate(labels): by.setdefault(y,[]).append(i)
    tr,va,te=[],[],[]
    for s in stimuli:
        idxs=by.get(s,[]); n=len(idxs); ntr=max(1,int(round(n*train_frac))); nva=max(1,int(round(n*val_frac))); nte=n-ntr-nva
        if nte<=0:
            nte=1
            if nva>1: nva-=1
            elif ntr>1: ntr-=1
        tr.extend(idxs[:ntr]); va.extend(idxs[ntr:ntr+nva]); te.extend(idxs[ntr+nva:ntr+nva+nte])
    return sorted(tr),sorted(va),sorted(te)

def sub(obs,y,meta,stims,idxs): return [obs[i] for i in idxs],[y[i] for i in idxs],[meta[i] for i in idxs],[stims[i] for i in idxs]
def merge(topo_ds,idxs):
    o,y,m,s=[],[],[],[]
    for i in idxs: o+=topo_ds[i]['obs']; y+=topo_ds[i]['labels']; m+=topo_ds[i]['meta']; s+=topo_ds[i]['stimuli']
    return o,y,m,s

def avg_population_for_stimulus(topo_ds, stimulus, max_trials=10):
    traces=[]
    for td in topo_ds:
        for obs,lab in zip(td['obs'],td['labels']):
            if lab==stimulus and 'population_rate_hz' in obs:
                traces.append(np.asarray(obs['population_rate_hz'],dtype=np.float32))
                if len(traces)>=max_trials: break
        if len(traces)>=max_trials: break
    if not traces: return []
    minlen=min(len(t) for t in traces)
    arr=np.stack([t[:minlen] for t in traces])
    mean=arr.mean(axis=0)
    if len(mean)>220:
        idx=np.linspace(0,len(mean)-1,220).astype(int); mean=mean[idx]
    return [float(x) for x in mean]

def avg_lfp_for_stimulus(topo_ds, stimulus, max_trials=10):
    traces=[]
    for td in topo_ds:
        for obs,lab in zip(td['obs'],td['labels']):
            if lab==stimulus and 'lfp_proxy_mv' in obs:
                traces.append(np.asarray(obs['lfp_proxy_mv'],dtype=np.float32))
                if len(traces)>=max_trials: break
        if len(traces)>=max_trials: break
    if not traces: return []
    minlen=min(len(t) for t in traces)
    arr=np.stack([t[:minlen] for t in traces])
    mean=arr.mean(axis=0)
    if len(mean)>220:
        idx=np.linspace(0,len(mean)-1,220).astype(int); mean=mean[idx]
    return [float(x) for x in mean]

def run_combo(combo, seed0):
    name=combo['name']; enc=combo['encoding_mode']; stimuli=STIMULUS_SETS[combo['set']]
    log(f'START {name}'); state['current_step']=f'Starting {name}'; save_status()
    inp=input_stats_baseline(stimuli,seed=seed0)
    run_results=[]; last_topo_ds=None
    for run_i in range(N_RUNS):
        run_seed=seed0+run_i*100000
        log(f'  {name} run {run_i+1}/{N_RUNS}')
        state['current_step']=f'{name} — run {run_i+1}/{N_RUNS}'; save_status()
        run_mapping_seed = 0 if enc=='fixed_global' else (run_seed+77777 if enc=='run_randomized_shared' else None)
        topo_ds=[]
        for topo_i in range(N_TOPOLOGIES):
            topo_seed=run_seed+topo_i*1000+1
            mapping_seed=(run_seed+50000+topo_i*997) if enc=='topology_randomized' else run_mapping_seed
            obs,labels,meta,stims,last_trial,last_stim = generate_topology_dataset(topo_seed,stimuli,TRIALS_PER_STIM,enc,int(mapping_seed),run_seed+topo_i*1000000,name,snapshot_every=25)
            topo_ds.append({'obs':obs,'labels':labels,'meta':meta,'stimuli':stims,'topology_seed':topo_seed,'mapping_seed':int(mapping_seed)})
        last_topo_ds=topo_ds
        train_idx=list(range(0,N_TRAIN)); val_idx=list(range(N_TRAIN,N_TRAIN+N_VAL)); test_idx=list(range(N_TRAIN+N_VAL,N_TOPOLOGIES))
        if not test_idx: test_idx=[val_idx.pop()]
        tr_o,tr_y,tr_m,tr_s=merge(topo_ds,train_idx); te_o,te_y,te_m,te_s=merge(topo_ds,test_idx)
        assert set(x['trial_id'] for x in tr_m).isdisjoint(set(x['trial_id'] for x in te_m))
        metrics={}
        m=eval_neuron_index(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+1); metrics['neuron_index_softmax']={'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy']}
        m=eval_features(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+2,extractor_name='full_population_invariant'); metrics['popinv_full_softmax']={'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy']}
        m=eval_features(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+3,extractor_name='total_activity'); metrics['popinv_total_activity_softmax']={'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy']}
        m=eval_features(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+4,extractor_name='distribution_shape'); metrics['popinv_distribution_shape_softmax']={'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy']}
        m=eval_features(tr_o,tr_y,te_o,te_y,stimuli,seed=run_seed+5,extractor_name='temporal_summary'); metrics['popinv_temporal_summary_softmax']={'accuracy':m['accuracy'],'balanced_accuracy':m['balanced_accuracy']}
        run_results.append({'run_index':run_i,'metrics':metrics,'n_train':len(tr_y),'n_test':len(te_y)})
        row=next(r for r in state['matrix'] if r['name']==name)
        row['runs_completed']=run_i+1; row['status']='running'
        accs=[rr['metrics']['popinv_full_softmax']['accuracy'] for rr in run_results]
        naccs=[rr['metrics']['neuron_index_softmax']['accuracy'] for rr in run_results]
        row['popinv_softmax_mean']=float(np.mean(accs)); row['popinv_softmax_std']=float(np.std(accs))
        row['neuron_softmax_mean']=float(np.mean(naccs)); row['neuron_softmax_std']=float(np.std(naccs))
        row['input_stats_coarse']=inp['coarse']; row['note']=f'last run popinv={accs[-1]:.3f}'
        state['progress']['completed_steps']+=1
        log(f'  {name} run {run_i+1}/{N_RUNS} done: popinv={accs[-1]:.3f} neuron={naccs[-1]:.3f}')
        save_status()
    colors=['#6fd3ff','#7dffca','#ffd166','#ff8b8b','#b89cff','#ffb86b','#8be9fd']
    rep_stims = [stimuli[0], stimuli[len(stimuli)//2], stimuli[-1]]
    for i,st in enumerate(rep_stims[:1]):
        if last_topo_ds:
            state['graphs']['impulses'].append({'name':f'{name.split("/")[0].strip()} | {st[:30]}','data':avg_population_for_stimulus(last_topo_ds,st),'color':colors[(len(state['graphs']['impulses']))%len(colors)]})
            state['graphs']['lfps'].append({'name':f'{name.split("/")[0].strip()} | {st[:30]}','data':avg_lfp_for_stimulus(last_topo_ds,st),'color':colors[(len(state['graphs']['lfps']))%len(colors)]})
    b=state.get('brain') or {}; bs=b.get('stats') or {}; bp=b.get('params') or state['params']
    state['graphs']['param_table'].append({
        'name':name,'dt_ms':bp.get('dt_ms'),'duration_ms':bp.get('duration_ms'),
        'baseline_ms':bp.get('baseline_window_ms'),'stim_window_ms':bp.get('stimulus_window_ms'),
        'response_window_ms':bp.get('response_window_ms'),'peak_latency_ms':bs.get('peak_latency_ms'),
        'mean_rate_hz':bs.get('mean_rate_hz'),'total_spikes':bs.get('total_spikes')
    })
    row=next(r for r in state['matrix'] if r['name']==name); row['status']='completed'; row['note']=f'done ({N_RUNS} runs)'
    save_status()
    return {
        'combo':combo,'stimuli':stimuli,'n_runs':N_RUNS,'input_stats_baseline':inp,'runs':run_results,
        'aggregate':{
            'popinv_full_softmax_mean': float(np.mean([r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results])),
            'popinv_full_softmax_std': float(np.std([r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results])),
            'neuron_index_softmax_mean': float(np.mean([r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results])),
            'neuron_index_softmax_std': float(np.std([r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results])),
            'total_activity_mean': float(np.mean([r['metrics']['popinv_total_activity_softmax']['accuracy'] for r in run_results])),
            'distribution_shape_mean': float(np.mean([r['metrics']['popinv_distribution_shape_softmax']['accuracy'] for r in run_results])),
            'temporal_summary_mean': float(np.mean([r['metrics']['popinv_temporal_summary_softmax']['accuracy'] for r in run_results])),
            'per_run_popinv_full':[r['metrics']['popinv_full_softmax']['accuracy'] for r in run_results],
            'per_run_neuron_index':[r['metrics']['neuron_index_softmax']['accuracy'] for r in run_results],
        }
    }

def shuffled_label_control():
    log('START shuffled-label control (S_boundary_order_swap, pop-inv)')
    state['current_step']='Shuffled-label control'; save_status()
    stimuli=STIMULUS_SETS['S_boundary_order_swap']
    cfg=make_cfg(99000, encoding_mode='topology_randomized', mapping_seed=99000)
    sim=Simulator(cfg); obs_list=[]; y_list=[]
    for si,stim in enumerate(stimuli):
        for rep in range(10):
            trial=sim.run_trial(stim,f'shuf_{si}_{rep}',trial_seed=99000+si*1000+rep)
            o=export_observation(trial,'extracellular_sim'); o['trial_id']=f'shuf_{si}_{rep}'; obs_list.append(o); y_list.append(stim)
            state['trials_completed']+=1
    train_o,train_y,test_o,test_y=[],[],[],[]
    by={}
    for o,y in zip(obs_list,y_list): by.setdefault(y,[]).append((o,y))
    for stim,items in by.items():
        for i,(o,y) in enumerate(items): (train_o if i<7 else test_o).append(o); (train_y if i<7 else test_y).append(y)
    fn=FEATURE_EXTRACTORS['full_population_invariant']
    Xtr=np.stack([fn(o) for o in train_o]); Xte=np.stack([fn(o) for o in test_o])
    accs=[]
    for i in range(100):
        sh=list(train_y); np.random.default_rng(99000+i).shuffle(sh)
        clf=SimpleSoftmax(lr=0.05,epochs=200,l2=0.01,seed=99000+i); clf.fit(Xtr,sh); preds=clf.predict(Xte)
        accs.append(float(sum(a==b for a,b in zip(preds,test_y))/len(test_y)))
    accs=np.array(accs)
    out={'n_repetitions':100,'chance':0.1,'mean_accuracy':float(np.mean(accs)),'std':float(np.std(accs)),'p95':float(np.quantile(accs,0.95)), 'max':float(np.max(accs))}
    log(f"Shuffled-label control: mean={out['mean_accuracy']:.3f} p95={out['p95']:.3f}")
    return out

def finalize_graphs(all_results, ctrl):
    labels=[r['combo']['name'].replace(' / ','\n') for r in all_results]
    state['graphs']['accuracy_by_test']={
        'labels':labels,
        'series':[
            {'name':'Pop-inv full', 'data':[r['aggregate']['popinv_full_softmax_mean'] for r in all_results], 'color':'#6fd3ff'},
            {'name':'Neuron-index', 'data':[r['aggregate']['neuron_index_softmax_mean'] for r in all_results], 'color':'#ff8b8b'},
        ]
    }
    state['graphs']['feature_decomposition']={
        'labels':labels,
        'series':[
            {'name':'Total activity','data':[r['aggregate']['total_activity_mean'] for r in all_results],'color':'#ffd166'},
            {'name':'Distrib shape','data':[r['aggregate']['distribution_shape_mean'] for r in all_results],'color':'#7dffca'},
            {'name':'Temporal summary','data':[r['aggregate']['temporal_summary_mean'] for r in all_results],'color':'#6fd3ff'},
            {'name':'Full pop-inv','data':[r['aggregate']['popinv_full_softmax_mean'] for r in all_results],'color':'#b89cff'},
        ]
    }
    b=state.get('brain') or {}
    lfp=b.get('lfp_proxy_mv') or []
    if lfp:
        bp=calc_band_power(lfp, state['params']['dt_ms'])
        state['graphs']['band_power']={'labels':['delta','theta','alpha','beta','gamma'],'series':[{'name':'relative power','data':[bp[k] for k in ['delta','theta','alpha','beta','gamma']],'color':'#6fd3ff'}],'maxY':max(max(bp.values())*1.3,0.001)}
    state['graphs']['param_table'].append({'name':'Shuffled-label control','dt_ms':state['params']['dt_ms'],'duration_ms':state['params']['duration_ms'],'baseline_ms':state['params']['baseline_window_ms'],'stim_window_ms':state['params']['stimulus_window_ms'],'response_window_ms':state['params']['response_window_ms'],'peak_latency_ms':'-','mean_rate_hz':'-','total_spikes':'-'})

def main():
    try:
        log('Phase 15 BIGGER BOUNDARY sentence test started')
        log(f'Combos={len(COMBOS)} runs={N_RUNS} topologies={N_TOPOLOGIES} (train/val/test={N_TRAIN}/{N_VAL}/{N_TOPOLOGIES-N_TRAIN-N_VAL}) trials/stim={TRIALS_PER_STIM} duration={DURATION_MS}ms dt={DT_MS}ms')
        state['status']='running'
        state['details']['config']={**state['params'],'n_runs':N_RUNS,'n_topologies':N_TOPOLOGIES,'train':N_TRAIN,'val':N_VAL,'test':N_TOPOLOGIES-N_TRAIN-N_VAL,'trials_per_stim':TRIALS_PER_STIM,'stimulus_sets':STIMULUS_SETS}
        save_status()
        all_results=[]; seeds=[1000,2000,3000,4000,5000,6000]
        for combo,seed0 in zip(COMBOS,seeds):
            res=run_combo(combo,seed0); all_results.append(res)
            jdump('PHASE15_BOUNDARY_RESULTS_PARTIAL.json',{'results':all_results})
            finalize_graphs(all_results,None); save_status()
        row={'name':'Shuffled-label control (order_swap C pop-inv)','status':'running','runs_completed':0,'runs_total':1,'popinv_softmax_mean':None,'popinv_softmax_std':None,'neuron_softmax_mean':None,'neuron_softmax_std':None,'input_stats_coarse':0.1,'note':'running'}
        state['matrix'].append(row); save_status()
        ctrl=shuffled_label_control()
        row.update({'status':'completed','runs_completed':1,'popinv_softmax_mean':ctrl['mean_accuracy'],'popinv_softmax_std':ctrl['std'],'note':f"mean={ctrl['mean_accuracy']:.3f} p95={ctrl['p95']:.3f} (chance 0.1)"})
        finalize_graphs(all_results,ctrl)
        summary={'completed_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_seconds':round(time.time()-start_time,2),'config':state['details']['config'],
                 'combos':[{'name':r['combo']['name'],'stimulus_set':r['combo']['set'],'condition':r['combo']['condition'],'input_stats_baseline':r['input_stats_baseline'],'aggregate':r['aggregate']} for r in all_results],
                 'shuffled_label_control':ctrl,
                 'notes':['Bigger/broader boundary sentence test (complete sentences).','Boundary sets: order-swap, negation, question/statement, tense, length.','Brain-testing params reported: dt/sample rate, epoch/baseline/stim/response windows, peak latency, LFP proxy, band power, SNR-like, rise/decay, Fano-like/CV.','Synthetic simulator only. Not real EEG/clinical/mind-reading.']}
        jdump('PHASE15_BOUNDARY_RESULTS.json',summary)
        jdump('PHASE15_BOUNDARY_FULL_RESULTS.json',{'summary':summary,'results':all_results})
        state['status']='completed'; state['current_step']='Completed'; state['details']['final_summary']=summary['combos']; state['details']['shuffled_label_control']=ctrl
        log(f"ALL DONE in {summary['elapsed_seconds']}s"); save_status()
    except Exception as e:
        tb=traceback.format_exc(); log(f'ERROR: {e}'); log(tb[-1500:])
        state['status']='error'; state['current_step']=f'Error: {e}'; state['details']['error']=str(e); save_status(); raise

if __name__=='__main__':
    main()
