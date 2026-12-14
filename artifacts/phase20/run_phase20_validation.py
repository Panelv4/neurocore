"""Phase 20 validation campaign (real execution).

Runs >=40 independently defined computational validation experiments.
No fabricated results: every record is produced by actual simulator execution.
"""
from __future__ import annotations

import json
import os
import time
import platform
import sys
import hashlib
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# repo root
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from neurocore.simulator.engine import (  # noqa: E402
    NetworkConfig,
    PlasticityConfig,
    StimulusConfig,
    SynapseConfig,
    TopologyConfig,
    Simulator,
)

OUT = ROOT / "artifacts" / "phase20"
RAW = OUT / "raw_results"
RAW.mkdir(parents=True, exist_ok=True)


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def window_rate(tr, start_ms: float, end_ms: float) -> float:
    pr = np.asarray(tr.population_rate_hz)
    dt = float(tr.dt_ms)
    s0 = max(0, int(start_ms / dt))
    s1 = min(len(pr), int(end_ms / dt))
    if s1 <= s0:
        return 0.0
    return float(np.mean(pr[s0:s1]))


def late_profile(tr, start_ms: float = 600.0) -> np.ndarray:
    counts = np.zeros(tr.n_neurons, dtype=np.float32)
    for i, times in enumerate(tr.spike_times_ms):
        t = np.asarray(times)
        counts[i] = float(np.sum(t >= start_ms))
    return counts


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    nx = float(np.linalg.norm(x)); ny = float(np.linalg.norm(y))
    if nx == 0.0 or ny == 0.0:
        return 0.0
    return float(np.dot(x, y) / (nx * ny))


def run_trial(cfg: NetworkConfig, stimulus: str, trial_id: str, trial_seed: int):
    sim = Simulator(cfg)
    tr = sim.run_trial(stimulus, trial_id, trial_seed=trial_seed)
    return sim, tr


def summarize_trial(tr) -> Dict[str, Any]:
    dur = float(tr.duration_ms)
    return {
        "total_spikes": int(np.asarray(tr.spike_counts).sum()),
        "mean_rate_hz": float(np.mean(tr.population_rate_hz)),
        "rate_0_100": window_rate(tr, 0, 100),
        "rate_100_300": window_rate(tr, 100, 300),
        "rate_300_600": window_rate(tr, 300, 600),
        "rate_600_end": window_rate(tr, 600, dur),
        "rate_last_200": window_rate(tr, max(0, dur - 200), dur),
        "active_neurons_late": int(np.sum(late_profile(tr, 600.0) > 0)),
        "metadata": {k: (bool(v) if isinstance(v, (np.bool_, bool)) else v) for k, v in tr.metadata.items()},
    }


def save(exp_id: str, record: Dict[str, Any]) -> None:
    (RAW / f"{exp_id}.json").write_text(json.dumps(record, indent=2, default=str))


# ---- experiment definitions ----

def E20_A1_baseline_fast_decay():
    # Baseline fast-only config should decay after stimulus (regression guard)
    cfg = NetworkConfig(n_excitatory=100, n_inhibitory=25, duration_ms=1000, dt_ms=1.0, seed=11,
        stimulus=StimulusConfig(input_neurons=30, pulse_current_nA=30.0, pulse_width_ms=30, background_rate_hz=6.0, encoding_mode='topology_randomized', mapping_seed=11),
        synapse=SynapseConfig(weight_exc_nA=4.0, weight_inh_nA=-3.5, p_exc=0.2, p_inh=0.15),
        plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    rows = []
    for s in [11,22,33,44,55]:
        _, tr = run_trial(cfg, "hello world", f"a1-{s}", s+1)
        rows.append(summarize_trial(tr))
    return {"seeds":[11,22,33,44,55], "rows":rows, "mean_late_rate": float(np.mean([r['rate_600_end'] for r in rows]))}


def E20_A2_baseline_determinism():
    cfg = NetworkConfig(n_excitatory=60, n_inhibitory=15, duration_ms=300, dt_ms=1.0, seed=7,
        stimulus=StimulusConfig(input_neurons=12, pulse_current_nA=20.0, pulse_width_ms=20, background_rate_hz=5.0, encoding_mode='topology_randomized', mapping_seed=7),
        synapse=SynapseConfig(weight_exc_nA=2.0, weight_inh_nA=-2.5, p_exc=0.2, p_inh=0.15),
        plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    _, t1 = run_trial(cfg, "determinism", "d1", 99)
    _, t2 = run_trial(cfg, "determinism", "d1", 99)
    same = bool(np.array_equal(t1.spike_counts, t2.spike_counts)) and bool(np.allclose(t1.population_rate_hz, t2.population_rate_hz))
    return {"same_seed_identical": same, "total_spikes": int(t1.spike_counts.sum())}


def E20_A3_baseline_different_seeds_differ():
    cfg = NetworkConfig(n_excitatory=60, n_inhibitory=15, duration_ms=300, dt_ms=1.0, seed=7,
        stimulus=StimulusConfig(input_neurons=12, pulse_current_nA=20.0, pulse_width_ms=20, background_rate_hz=5.0, encoding_mode='topology_randomized', mapping_seed=7),
        synapse=SynapseConfig(weight_exc_nA=2.0, weight_inh_nA=-2.5, p_exc=0.2, p_inh=0.15),
        plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    _, t1 = run_trial(cfg, "hello", "d1", 1)
    _, t2 = run_trial(cfg, "hello", "d2", 2)
    differ = not bool(np.array_equal(t1.spike_counts, t2.spike_counts))
    return {"different_seeds_differ": differ, "spikes_1": int(t1.spike_counts.sum()), "spikes_2": int(t2.spike_counts.sum())}


def E20_A4_backward_compat_default_metadata():
    cfg = NetworkConfig()
    sim = Simulator(cfg)
    tr = sim.run_trial("test", "t", trial_seed=1)
    m = tr.metadata
    return {
        "slow_exc_enabled": m.get("slow_exc_enabled"),
        "slow_inh_enabled": m.get("slow_inh_enabled"),
        "homeostasis_in_loop": m.get("homeostasis_in_loop"),
        "topology_mode": m.get("topology_mode"),
        "reset_state_each_trial": m.get("reset_state_each_trial"),
    }


def E20_A5_legacy_config_no_new_fields():
    # Construct config without new Phase 20 fields explicitly set (defaults only)
    cfg = NetworkConfig(n_excitatory=40, n_inhibitory=10, duration_ms=200, dt_ms=1.0, seed=3,
        stimulus=StimulusConfig(input_neurons=10, pulse_current_nA=15.0, pulse_width_ms=10),
        synapse=SynapseConfig(), plasticity=PlasticityConfig(enabled=False))
    _, tr = run_trial(cfg, "legacy", "l1", 5)
    return {"ran": True, "total_spikes": int(tr.spike_counts.sum()), "finite": bool(np.isfinite(tr.population_rate_hz).all())}


def E20_B1_slow_normalized_charge_equivalence():
    base = SynapseConfig(weight_exc_nA=4.0, weight_inh_nA=-3.5, p_exc=0.2, p_inh=0.15)
    slow = SynapseConfig(weight_exc_nA=4.0, weight_inh_nA=-3.5, p_exc=0.2, p_inh=0.15,
        slow_exc_enabled=True, slow_exc_tau_ms=100.0, slow_exc_fraction=0.4, slow_exc_charge_normalized=True)
    rows=[]
    for syn,label in [(base,'fast'),(slow,'slow_norm')]:
        cfg = NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1000,dt_ms=1.0,seed=11,
            stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=6.0,encoding_mode='topology_randomized',mapping_seed=11),
            synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
        seed_rows=[]
        for s in [11,22,33,44,55]:
            _,tr = run_trial(cfg,'hello world',f'b1-{label}-{s}',s+1)
            seed_rows.append(summarize_trial(tr))
        rows.append({"label":label,"mean_total_spikes":float(np.mean([r['total_spikes'] for r in seed_rows])),
                     "mean_late_rate":float(np.mean([r['rate_600_end'] for r in seed_rows])),
                     "rows":seed_rows})
    fast=rows[0]; slowr=rows[1]
    # charge-normalized should be close-ish in total drive (not identical due to timing distribution)
    ratio = slowr['mean_total_spikes'] / max(fast['mean_total_spikes'],1.0)
    return {"fast":fast,"slow_norm":slowr,"total_spike_ratio_slow_over_fast":ratio}


def E20_B2_slow_normalized_stability():
    syn = SynapseConfig(weight_exc_nA=4.0, weight_inh_nA=-3.5, p_exc=0.2, p_inh=0.15,
        slow_exc_enabled=True, slow_exc_tau_ms=150.0, slow_exc_fraction=0.5, slow_exc_charge_normalized=True)
    cfg = NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1500,dt_ms=1.0,seed=11,
        stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=6.0,encoding_mode='topology_randomized',mapping_seed=11),
        synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    rows=[]
    for s in [11,22,33,44,55]:
        _,tr=run_trial(cfg,'stability',f'b2-{s}',s+1)
        rows.append(summarize_trial(tr))
    return {"seeds":[11,22,33,44,55],"rows":rows,
            "max_late_rate": float(max(r['rate_600_end'] for r in rows)),
            "all_finite": all(np.isfinite(r['mean_rate_hz']) for r in rows)}


def E20_B3_slow_norm_vs_no_slow_same_total_charge_proxy():
    # Compare late rates: normalized slow should not create runaway vs baseline
    base = SynapseConfig(weight_exc_nA=3.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.15)
    slow = SynapseConfig(weight_exc_nA=3.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.15,
        slow_exc_enabled=True,slow_exc_tau_ms=100.0,slow_exc_fraction=0.3,slow_exc_charge_normalized=True)
    out={}
    for label,syn in [('base',base),('slow_norm',slow)]:
        rates=[]
        for s in [1,2,3,4,5,6,7,8]:
            cfg=NetworkConfig(n_excitatory=80,n_inhibitory=20,duration_ms=800,dt_ms=1.0,seed=s,
                stimulus=StimulusConfig(input_neurons=20,pulse_current_nA=25.0,pulse_width_ms=20,background_rate_hz=5.0,encoding_mode='topology_randomized',mapping_seed=s),
                synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
            _,tr=run_trial(cfg,'probe',f'b3-{label}-{s}',s+10)
            rates.append(window_rate(tr,600,800))
        out[label]={'mean_late_rate':float(np.mean(rates)),'std':float(np.std(rates)),'rates':rates}
    return out


def E20_B4_slow_tau_effect_normalized():
    # With charge normalization, different taus should have similar total charge but different temporal spread
    res=[]
    for tau in [20.0,50.0,100.0,200.0]:
        syn=SynapseConfig(weight_exc_nA=4.0,weight_inh_nA=-3.5,p_exc=0.2,p_inh=0.15,
            slow_exc_enabled=True,slow_exc_tau_ms=tau,slow_exc_fraction=0.5,slow_exc_charge_normalized=True)
        rows=[]
        for s in [11,22,33,44,55]:
            cfg=NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1200,dt_ms=1.0,seed=11,
                stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=6.0,encoding_mode='topology_randomized',mapping_seed=11),
                synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
            _,tr=run_trial(cfg,'tau',f'b4-{tau}-{s}',s+1)
            rows.append(summarize_trial(tr))
        res.append({'tau_ms':tau,'mean_total':float(np.mean([r['total_spikes'] for r in rows])),
                    'mean_late':float(np.mean([r['rate_600_end'] for r in rows])),
                    'mean_100_300':float(np.mean([r['rate_100_300'] for r in rows]))})
    return {'tau_sweep':res}


def E20_B5_slow_inhibitory_normalized():
    syn=SynapseConfig(weight_exc_nA=4.0,weight_inh_nA=-3.5,p_exc=0.2,p_inh=0.15,
        slow_exc_enabled=False, slow_inh_enabled=True, slow_inh_tau_ms=50.0, slow_inh_fraction=0.5, slow_inh_charge_normalized=True)
    cfg=NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1000,dt_ms=1.0,seed=11,
        stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=6.0,encoding_mode='topology_randomized',mapping_seed=11),
        synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    rows=[]
    for s in [11,22,33,44,55]:
        _,tr=run_trial(cfg,'inh',f'b5-{s}',s+1); rows.append(summarize_trial(tr))
    return {'seeds':[11,22,33,44,55],'mean_total':float(np.mean([r['total_spikes'] for r in rows])),
            'mean_late':float(np.mean([r['rate_600_end'] for r in rows])),'rows':rows}


def E20_C_raw_sweep(we, frac, wi, tau=100.0, seeds=(11,22,33,44,55), label=''):
    syn=SynapseConfig(weight_exc_nA=we,weight_inh_nA=wi,p_exc=0.2,p_inh=0.15,
        slow_exc_enabled=True,slow_exc_tau_ms=tau,slow_exc_fraction=frac,slow_exc_charge_normalized=False)
    cfg=NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1200,dt_ms=1.0,seed=11,
        stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=6.0,encoding_mode='topology_randomized',mapping_seed=11),
        synapse=syn, plasticity=PlasticityConfig(enabled=False), noise_std_mv=1.0)
    rows=[]
    for s in seeds:
        _,tr=run_trial(cfg,'raw',f'{label}-{s}',s+1); rows.append(summarize_trial(tr))
    return {'params':{'we':we,'frac':frac,'wi':wi,'tau':tau,'normalized':False},'seeds':list(seeds),
            'mean_late':float(np.mean([r['rate_600_end'] for r in rows])),
            'mean_last200':float(np.mean([r['rate_last_200'] for r in rows])),
            'mean_total':float(np.mean([r['total_spikes'] for r in rows])),
            'rows':rows}

def E20_C1(): return E20_C_raw_sweep(1.5,0.2,-3.0,label='c1')
def E20_C2(): return E20_C_raw_sweep(2.0,0.2,-3.0,label='c2')
def E20_C3(): return E20_C_raw_sweep(2.5,0.2,-3.0,label='c3')
def E20_C4(): return E20_C_raw_sweep(1.5,0.3,-3.0,label='c4')
def E20_C5(): return E20_C_raw_sweep(2.0,0.3,-3.0,label='c5')
def E20_C6(): return E20_C_raw_sweep(2.5,0.3,-3.0,label='c6')
def E20_C7(): return E20_C_raw_sweep(2.0,0.25,-4.0,label='c7')
def E20_C8(): return E20_C_raw_sweep(2.0,0.25,-2.0,label='c8')


def E20_D_homeo(we,frac,wi,eta,target,tau_h,max_off,seeds=(11,22,33,44,55),label=''):
    syn=SynapseConfig(weight_exc_nA=we,weight_inh_nA=wi,p_exc=0.2,p_inh=0.15,
        slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=frac,slow_exc_charge_normalized=False)
    pl=PlasticityConfig(enabled=False,homeostasis_in_loop=True,homeostasis_target_rate_hz=target,
        homeostasis_tau_rate_ms=tau_h,homeostasis_eta=eta,homeostasis_max_offset_mv=max_off)
    cfg=NetworkConfig(n_excitatory=100,n_inhibitory=25,duration_ms=1500,dt_ms=1.0,seed=11,
        stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=30.0,pulse_width_ms=30,background_rate_hz=5.0,encoding_mode='topology_randomized',mapping_seed=11),
        synapse=syn, plasticity=pl, noise_std_mv=1.0)
    rows=[]
    for s in seeds:
        _,tr=run_trial(cfg,'homeo',f'{label}-{s}',s+1)
        sr=summarize_trial(tr)
        sr['homeostasis_offset_mean_mv']=tr.metadata.get('homeostasis_offset_mean_mv')
        sr['homeostasis_offset_max_mv']=tr.metadata.get('homeostasis_offset_max_mv')
        rows.append(sr)
    return {'params':{'we':we,'frac':frac,'wi':wi,'eta':eta,'target':target,'tau_h':tau_h,'max_off':max_off},
            'seeds':list(seeds),
            'mean_late':float(np.mean([r['rate_600_end'] for r in rows])),
            'mean_last200':float(np.mean([r['rate_last_200'] for r in rows])),
            'mean_offset':float(np.mean([r['homeostasis_offset_mean_mv'] for r in rows])),
            'rows':rows}

def E20_D1(): return E20_D_homeo(2.5,0.2,-3.0,eta=0.001,target=8.0,tau_h=1000.0,max_off=20.0,label='d1')
def E20_D2(): return E20_D_homeo(2.5,0.2,-3.0,eta=0.01,target=8.0,tau_h=500.0,max_off=30.0,label='d2')
def E20_D3(): return E20_D_homeo(2.5,0.2,-3.0,eta=0.02,target=8.0,tau_h=300.0,max_off=40.0,label='d3')
def E20_D4(): return E20_D_homeo(2.5,0.25,-3.0,eta=0.02,target=10.0,tau_h=300.0,max_off=40.0,label='d4')
def E20_D5(): return E20_D_homeo(3.0,0.3,-3.0,eta=0.02,target=10.0,tau_h=300.0,max_off=40.0,label='d5')
def E20_D6(): return E20_D_homeo(2.0,0.25,-4.0,eta=0.02,target=8.0,tau_h=400.0,max_off=35.0,label='d6')


def E20_E_cluster(seed, n_clusters=4, intra=3.0, inter=0.1, label=''):
    topo=TopologyConfig(mode='clustered_ei',n_clusters=n_clusters,
        intra_cluster_p_exc_mult=intra,inter_cluster_p_exc_mult=inter,
        intra_cluster_p_inh_mult=0.5,inter_cluster_p_inh_mult=1.5)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.2)
    cfg=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=800,dt_ms=1.0,seed=seed,
        stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=25.0,pulse_width_ms=30,background_rate_hz=5.0,encoding_mode='topology_randomized',mapping_seed=seed),
        synapse=syn,plasticity=PlasticityConfig(enabled=False),topology=topo,noise_std_mv=1.0)
    sim=Simulator(cfg)
    exc_idx=np.where(sim.neuron_types==0)[0]
    cluster_of={int(n):int(sim.exc_cluster[i]) for i,n in enumerate(exc_idx)}
    intra_e=inter_e=0
    for pre,post in zip(sim.syn_pre,sim.syn_post):
        pre=int(pre);post=int(post)
        if pre in cluster_of and post in cluster_of:
            if cluster_of[pre]==cluster_of[post]: intra_e+=1
            else: inter_e+=1
    _,tr=run_trial(cfg,'cluster',f'{label}-{seed}',seed+1)
    return {'seed':seed,'n_clusters':n_clusters,'intra_exc_edges':intra_e,'inter_exc_edges':inter_e,
            'intra_inter_ratio': float(intra_e/max(inter_e,1)),
            'n_synapses':int(len(sim.syn_pre)),
            'trial':summarize_trial(tr)}

def E20_E1(): return E20_E_cluster(11,label='e1')
def E20_E2(): return E20_E_cluster(22,label='e2')
def E20_E3(): return E20_E_cluster(33,label='e3')
def E20_E4(): return E20_E_cluster(44,n_clusters=2,label='e4')
def E20_E5(): return E20_E_cluster(55,n_clusters=6,label='e5')
def E20_E6():
    # compare clustered vs random edge structure
    topo_c=TopologyConfig(mode='clustered_ei',n_clusters=4,intra_cluster_p_exc_mult=3.0,inter_cluster_p_exc_mult=0.1)
    topo_r=TopologyConfig(mode='random')
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.2)
    out={}
    for name,topo in [('clustered',topo_c),('random',topo_r)]:
        cfg=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=600,dt_ms=1.0,seed=11,
            stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=25.0,pulse_width_ms=30,background_rate_hz=5.0,encoding_mode='topology_randomized',mapping_seed=11),
            synapse=syn,plasticity=PlasticityConfig(enabled=False),topology=topo,noise_std_mv=1.0)
        sim=Simulator(cfg)
        _,tr=run_trial(cfg,'cmp',f'e6-{name}',12)
        out[name]={'n_synapses':int(len(sim.syn_pre)),'mean_late':window_rate(tr,400,600),'total':int(tr.spike_counts.sum())}
    return out


def E20_F_selectivity(syn, topo, pl, seeds=(11,22,33,44,55), label='', duration=1500, pulse=50, cur=35.0):
    rows=[]
    for seed in seeds:
        def mk(stim, ts, ms):
            cfg=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=duration,dt_ms=1.0,seed=seed,
                stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=cur,pulse_width_ms=pulse,background_rate_hz=4.0,encoding_mode='topology_randomized',mapping_seed=ms),
                synapse=syn, plasticity=pl, topology=topo, noise_std_mv=1.0)
            sim=Simulator(cfg); tr=sim.run_trial(stim,stim,trial_seed=ts)
            return sim,tr
        sim_a,tr_a=mk('apple',seed+1,seed)
        sim_b,tr_b=mk('banana',seed+2,seed)
        sim_a2,tr_a2=mk('apple',seed+3,seed)
        a,b,a2=late_profile(tr_a,600),late_profile(tr_b,600),late_profile(tr_a2,600)
        rows.append({
            'seed':seed,
            'rate_a_late':window_rate(tr_a,600,duration),'rate_b_late':window_rate(tr_b,600,duration),
            'rate_a_last200':window_rate(tr_a,duration-200,duration),
            'cos_same':cosine(a,a2),'cos_diff':cosine(a,b),
            'active_a':int((a>0).sum()),'active_b':int((b>0).sum()),
            'total_a':int(tr_a.spike_counts.sum()),
        })
    return {
        'label':label,
        'params':{'syn':asdict(syn),'topology':asdict(topo),'plasticity':{k:v for k,v in asdict(pl).items()}},
        'seeds':list(seeds),
        'mean_rate_a_late':float(np.mean([r['rate_a_late'] for r in rows])),
        'mean_rate_b_late':float(np.mean([r['rate_b_late'] for r in rows])),
        'mean_cos_same':float(np.mean([r['cos_same'] for r in rows])),
        'mean_cos_diff':float(np.mean([r['cos_diff'] for r in rows])),
        'mean_selectivity_margin':float(np.mean([r['cos_same']-r['cos_diff'] for r in rows])),
        'mean_active_a':float(np.mean([r['active_a'] for r in rows])),
        'rows':rows,
    }

# F experiments: attractor/persistence investigation
TOPO_C=TopologyConfig(mode='clustered_ei',n_clusters=4,intra_cluster_p_exc_mult=3.0,inter_cluster_p_exc_mult=0.1,intra_cluster_p_inh_mult=0.5,inter_cluster_p_inh_mult=3.0)
TOPO_R=TopologyConfig(mode='random')
PL_OFF=PlasticityConfig(enabled=False)
PL_HOME=PlasticityConfig(enabled=False,homeostasis_in_loop=True,homeostasis_target_rate_hz=8.0,homeostasis_tau_rate_ms=400.0,homeostasis_eta=0.02,homeostasis_max_offset_mv=35.0)

def E20_F1():
    # Baseline random, fast only (no attractor expected)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.2)
    return E20_F_selectivity(syn,TOPO_R,PL_OFF,label='F1_random_fast')

def E20_F2():
    # Clustered, fast only
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-3.0,p_exc=0.2,p_inh=0.2)
    return E20_F_selectivity(syn,TOPO_C,PL_OFF,label='F2_clustered_fast')

def E20_F3():
    # Clustered + slow raw (saturating regime) - expected global saturation / no selectivity
    syn=SynapseConfig(weight_exc_nA=2.5,weight_inh_nA=-2.5,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=150.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    return E20_F_selectivity(syn,TOPO_C,PL_OFF,label='F3_clustered_slow_raw_saturating')

def E20_F4():
    # Clustered + slow raw + homeostasis (tuned non-sat regime)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    return E20_F_selectivity(syn,TOPO_C,PL_HOME,label='F4_clustered_slow_homeo_tuned')

def E20_F5():
    # Same as F4 but random topology (control for topology contribution)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    return E20_F_selectivity(syn,TOPO_R,PL_HOME,label='F5_random_slow_homeo_control')

def E20_F6():
    # Same as F4 but no homeostasis (control for homeostasis contribution)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    return E20_F_selectivity(syn,TOPO_C,PL_OFF,label='F6_clustered_slow_nohomeo_control')

def E20_F7():
    # Same as F4 but no slow synapse (control for slow-syn contribution)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=False)
    return E20_F_selectivity(syn,TOPO_C,PL_HOME,label='F7_clustered_noslow_homeo_control')

def E20_F8():
    # Alternative tuned regime
    syn=SynapseConfig(weight_exc_nA=2.5,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.2,slow_exc_charge_normalized=False)
    return E20_F_selectivity(syn,TOPO_C,PL_HOME,label='F8_clustered_slow_homeo_alt')


def E20_G1():
    # Control: same as F4 but shuffled/independent mapping seeds per stimulus (breaks mapping consistency) -> not directly applicable but we use different trial seeds
    # Instead: compare stimulus-specific vs no-stimulus baseline
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    rows=[]
    for seed in [11,22,33,44,55]:
        cfg=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=1500,dt_ms=1.0,seed=seed,
            stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=35.0,pulse_width_ms=50,background_rate_hz=4.0,encoding_mode='topology_randomized',mapping_seed=seed),
            synapse=syn, plasticity=PL_HOME, topology=TOPO_C, noise_std_mv=1.0)
        _,tr_stim=run_trial(cfg,'apple','stim',seed+1)
        # no-stimulus control: zero pulse width / zero current
        cfg2=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=1500,dt_ms=1.0,seed=seed,
            stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=0.0,pulse_width_ms=0,background_rate_hz=4.0,encoding_mode='topology_randomized',mapping_seed=seed),
            synapse=syn, plasticity=PL_HOME, topology=TOPO_C, noise_std_mv=1.0)
        _,tr_nostim=run_trial(cfg2,'apple','nostim',seed+1)
        rows.append({'seed':seed,'late_stim':window_rate(tr_stim,600,1500),'late_nostim':window_rate(tr_nostim,600,1500),
                     'total_stim':int(tr_stim.spike_counts.sum()),'total_nostim':int(tr_nostim.spike_counts.sum())})
    return {'rows':rows,'mean_late_stim':float(np.mean([r['late_stim'] for r in rows])),
            'mean_late_nostim':float(np.mean([r['late_nostim'] for r in rows])),
            'interpretation':'Tests whether sustained activity depends on stimulus onset vs spontaneous/background only.'}

def E20_G2():
    # Stronger inter-cluster inhibition ablation
    topo_weak=TopologyConfig(mode='clustered_ei',n_clusters=4,intra_cluster_p_exc_mult=3.0,inter_cluster_p_exc_mult=0.1,intra_cluster_p_inh_mult=0.5,inter_cluster_p_inh_mult=1.0)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    r_strong=E20_F_selectivity(syn,TOPO_C,PL_HOME,seeds=(11,22,33,44,55),label='G2_strong_inh')
    r_weak=E20_F_selectivity(syn,topo_weak,PL_HOME,seeds=(11,22,33,44,55),label='G2_weak_inh')
    return {'strong_inter_inh':{'mean_rate':r_strong['mean_rate_a_late'],'mean_selectivity':r_strong['mean_selectivity_margin'],'mean_cos_same':r_strong['mean_cos_same'],'mean_cos_diff':r_strong['mean_cos_diff']},
            'weak_inter_inh':{'mean_rate':r_weak['mean_rate_a_late'],'mean_selectivity':r_weak['mean_selectivity_margin'],'mean_cos_same':r_weak['mean_cos_same'],'mean_cos_diff':r_weak['mean_cos_diff']}}

def E20_G3():
    # Homeostasis ablation under saturating regime
    syn=SynapseConfig(weight_exc_nA=2.5,weight_inh_nA=-2.5,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=150.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    r_no=E20_F_selectivity(syn,TOPO_C,PL_OFF,seeds=(11,22,33,44,55),label='G3_no_homeo')
    r_h=E20_F_selectivity(syn,TOPO_C,PL_HOME,seeds=(11,22,33,44,55),label='G3_homeo')
    return {'no_homeostasis':{'mean_rate':r_no['mean_rate_a_late'],'mean_selectivity':r_no['mean_selectivity_margin']},
            'with_homeostasis':{'mean_rate':r_h['mean_rate_a_late'],'mean_selectivity':r_h['mean_selectivity_margin']}}

def E20_G4():
    # Slow-synapse ablation
    syn_slow=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    syn_fast=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=False)
    r_slow=E20_F_selectivity(syn_slow,TOPO_C,PL_HOME,seeds=(11,22,33,44,55),label='G4_slow')
    r_fast=E20_F_selectivity(syn_fast,TOPO_C,PL_HOME,seeds=(11,22,33,44,55),label='G4_fast')
    return {'slow_on':{'mean_rate':r_slow['mean_rate_a_late'],'mean_selectivity':r_slow['mean_selectivity_margin']},
            'slow_off':{'mean_rate':r_fast['mean_rate_a_late'],'mean_selectivity':r_fast['mean_selectivity_margin']}}

def E20_G5():
    # Topology ablation (clustered vs random) in tuned regime
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    r_c=E20_F_selectivity(syn,TOPO_C,PL_HOME,seeds=(11,22,33,44,55),label='G5_clustered')
    r_r=E20_F_selectivity(syn,TOPO_R,PL_HOME,seeds=(11,22,33,44,55),label='G5_random')
    return {'clustered':{'mean_rate':r_c['mean_rate_a_late'],'mean_selectivity':r_c['mean_selectivity_margin'],'mean_cos_same':r_c['mean_cos_same'],'mean_cos_diff':r_c['mean_cos_diff']},
            'random':{'mean_rate':r_r['mean_rate_a_late'],'mean_selectivity':r_r['mean_selectivity_margin'],'mean_cos_same':r_r['mean_cos_same'],'mean_cos_diff':r_r['mean_cos_diff']}}

def E20_G6():
    # Longer duration stability check (does "persistent" state survive to 3000ms?)
    syn=SynapseConfig(weight_exc_nA=2.0,weight_inh_nA=-5.0,p_exc=0.2,p_inh=0.2, slow_exc_enabled=True,slow_exc_tau_ms=120.0,slow_exc_fraction=0.25,slow_exc_charge_normalized=False)
    rows=[]
    for seed in [11,22,33,44,55]:
        cfg=NetworkConfig(n_excitatory=120,n_inhibitory=30,duration_ms=3000,dt_ms=1.0,seed=seed,
            stimulus=StimulusConfig(input_neurons=30,pulse_current_nA=35.0,pulse_width_ms=50,background_rate_hz=4.0,encoding_mode='topology_randomized',mapping_seed=seed),
            synapse=syn, plasticity=PL_HOME, topology=TOPO_C, noise_std_mv=1.0)
        _,tr=run_trial(cfg,'apple','long',seed+1)
        rows.append({'seed':seed,
                     'rate_600_1000':window_rate(tr,600,1000),
                     'rate_1000_2000':window_rate(tr,1000,2000),
                     'rate_2000_3000':window_rate(tr,2000,3000),
                     'rate_last_200':window_rate(tr,2800,3000),
                     'total':int(tr.spike_counts.sum())})
    return {'rows':rows,
            'mean_600_1000':float(np.mean([r['rate_600_1000'] for r in rows])),
            'mean_1000_2000':float(np.mean([r['rate_1000_2000'] for r in rows])),
            'mean_2000_3000':float(np.mean([r['rate_2000_3000'] for r in rows]))}


EXPERIMENTS = [
    ("E20-A1", "Baseline fast-only decay (regression guard)", "A_baseline", E20_A1_baseline_fast_decay),
    ("E20-A2", "Determinism same seed", "A_baseline", E20_A2_baseline_determinism),
    ("E20-A3", "Different seeds differ", "A_baseline", E20_A3_baseline_different_seeds_differ),
    ("E20-A4", "Backward-compat default metadata", "A_baseline", E20_A4_backward_compat_default_metadata),
    ("E20-A5", "Legacy config no new fields explicit", "A_baseline", E20_A5_legacy_config_no_new_fields),
    ("E20-B1", "Slow normalized charge-equivalence proxy", "B_slow_synapse", E20_B1_slow_normalized_charge_equivalence),
    ("E20-B2", "Slow normalized stability", "B_slow_synapse", E20_B2_slow_normalized_stability),
    ("E20-B3", "Slow normalized vs baseline late-rate", "B_slow_synapse", E20_B3_slow_norm_vs_no_slow_same_total_charge_proxy),
    ("E20-B4", "Slow tau sweep (normalized)", "B_slow_synapse", E20_B4_slow_tau_effect_normalized),
    ("E20-B5", "Slow inhibitory normalized", "B_slow_synapse", E20_B5_slow_inhibitory_normalized),
    ("E20-C1", "Raw slow sweep we=1.5 frac=0.2", "C_raw_slow_sweep", E20_C1),
    ("E20-C2", "Raw slow sweep we=2.0 frac=0.2", "C_raw_slow_sweep", E20_C2),
    ("E20-C3", "Raw slow sweep we=2.5 frac=0.2", "C_raw_slow_sweep", E20_C3),
    ("E20-C4", "Raw slow sweep we=1.5 frac=0.3", "C_raw_slow_sweep", E20_C4),
    ("E20-C5", "Raw slow sweep we=2.0 frac=0.3", "C_raw_slow_sweep", E20_C5),
    ("E20-C6", "Raw slow sweep we=2.5 frac=0.3", "C_raw_slow_sweep", E20_C6),
    ("E20-C7", "Raw slow sweep we=2.0 frac=0.25 wi=-4.0", "C_raw_slow_sweep", E20_C7),
    ("E20-C8", "Raw slow sweep we=2.0 frac=0.25 wi=-2.0", "C_raw_slow_sweep", E20_C8),
    ("E20-D1", "Homeostasis mild (raw slow saturating base)", "D_homeostasis", E20_D1),
    ("E20-D2", "Homeostasis moderate", "D_homeostasis", E20_D2),
    ("E20-D3", "Homeostasis strong", "D_homeostasis", E20_D3),
    ("E20-D4", "Homeostasis strong higher frac", "D_homeostasis", E20_D4),
    ("E20-D5", "Homeostasis strong aggressive drive", "D_homeostasis", E20_D5),
    ("E20-D6", "Homeostasis tuned moderate regime", "D_homeostasis", E20_D6),
    ("E20-E1", "Clustered topology structure seed=11", "E_topology", E20_E1),
    ("E20-E2", "Clustered topology structure seed=22", "E_topology", E20_E2),
    ("E20-E3", "Clustered topology structure seed=33", "E_topology", E20_E3),
    ("E20-E4", "Clustered topology n_clusters=2", "E_topology", E20_E4),
    ("E20-E5", "Clustered topology n_clusters=6", "E_topology", E20_E5),
    ("E20-E6", "Clustered vs random comparison", "E_topology", E20_E6),
    ("E20-F1", "Selectivity: random fast baseline", "F_attractor", E20_F1),
    ("E20-F2", "Selectivity: clustered fast", "F_attractor", E20_F2),
    ("E20-F3", "Selectivity: clustered slow raw saturating", "F_attractor", E20_F3),
    ("E20-F4", "Selectivity: clustered slow+homeo tuned", "F_attractor", E20_F4),
    ("E20-F5", "Control: random slow+homeo (no cluster)", "F_attractor", E20_F5),
    ("E20-F6", "Control: clustered slow no homeo", "F_attractor", E20_F6),
    ("E20-F7", "Control: clustered homeo no slow", "F_attractor", E20_F7),
    ("E20-F8", "Selectivity: clustered slow+homeo alt", "F_attractor", E20_F8),
    ("E20-G1", "Causal: stimulus vs no-stimulus onset", "G_causal", E20_G1),
    ("E20-G2", "Ablation: inter-cluster inhibition strength", "G_causal", E20_G2),
    ("E20-G3", "Ablation: homeostasis on saturating regime", "G_causal", E20_G3),
    ("E20-G4", "Ablation: slow synapse on/off", "G_causal", E20_G4),
    ("E20-G5", "Ablation: clustered vs random topology", "G_causal", E20_G5),
    ("E20-G6", "Stability: 3000ms long duration", "G_causal", E20_G6),
]


def main():
    t0 = time.time()
    registry = []
    results_index = []
    failures = []
    for exp_id, name, family, fn in EXPERIMENTS:
        entry = {
            "id": exp_id,
            "name": name,
            "family": family,
            "status": "PENDING",
            "started_at": None,
            "finished_at": None,
            "duration_s": None,
            "artifact": f"artifacts/phase20/raw_results/{exp_id}.json",
            "error": None,
        }
        print(f"RUN {exp_id}: {name}", flush=True)
        entry["started_at"] = now_iso()
        s = time.time()
        try:
            result = fn()
            record = {
                "id": exp_id,
                "name": name,
                "family": family,
                "status": "COMPLETED",
                "timestamp_utc": now_iso(),
                "duration_s": round(time.time() - s, 3),
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "result": result,
            }
            save(exp_id, record)
            entry["status"] = "COMPLETED"
            entry["duration_s"] = record["duration_s"]
            entry["finished_at"] = record["timestamp_utc"]
            results_index.append({"id": exp_id, "name": name, "family": family, "status": "COMPLETED", "duration_s": record["duration_s"]})
        except Exception as e:
            entry["status"] = "FAILED"
            entry["finished_at"] = now_iso()
            entry["duration_s"] = round(time.time() - s, 3)
            entry["error"] = repr(e)
            failures.append({"id": exp_id, "error": repr(e)})
            save(exp_id, {"id": exp_id, "name": name, "family": family, "status": "FAILED", "error": repr(e), "timestamp_utc": now_iso()})
            print(f"  FAILED: {e}", flush=True)
        registry.append(entry)
        print(f"  -> {entry['status']} ({entry['duration_s']}s)", flush=True)

    total_s = round(time.time() - t0, 3)
    summary = {
        "campaign": "Phase 20 validation",
        "timestamp_utc": now_iso(),
        "total_wall_s": total_s,
        "total_experiments": len(EXPERIMENTS),
        "completed": sum(1 for r in registry if r['status']=='COMPLETED'),
        "failed": sum(1 for r in registry if r['status']=='FAILED'),
        "by_family": {},
        "failures": failures,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
    }
    for r in registry:
        fam=r['family']; summary['by_family'].setdefault(fam,{'completed':0,'failed':0})
        summary['by_family'][fam]['completed' if r['status']=='COMPLETED' else 'failed'] += 1

    (OUT / "EXPERIMENT_REGISTRY.json").write_text(json.dumps(registry, indent=2))
    (OUT / "RESULTS_INDEX.json").write_text(json.dumps(results_index, indent=2))
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
