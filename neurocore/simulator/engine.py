from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import hashlib
import numpy as np


@dataclass
class LIFModelConfig:
    """Leaky Integrate-and-Fire neuron model parameters.

    Model (Euler, dt in ms):
      dV/dt = (-(V - V_rest) + R*I_syn + R*I_ext + noise) / tau_m
      if V >= V_thresh and not refractory: spike, V = V_reset, refractory timer = t_ref

    This is a standard LIF model (Lapicque). Not a biological claim of human-neuron equivalence.
    """
    name: str = "lif"
    tau_m_ms: float = 20.0
    v_rest_mv: float = -65.0
    v_reset_mv: float = -65.0
    v_thresh_mv: float = -55.0
    t_ref_ms: float = 2.0
    resistance_mohm: float = 1.0  # so current in nA gives mV


@dataclass
class ALIFModelConfig(LIFModelConfig):
    """Adaptive LIF (simple spike-frequency adaptation).

    Adds adaptation current/threshold increment:
      theta = v_thresh + a
      da/dt = -a/tau_a; on spike: a += delta_a
    """
    name: str = "alif"
    tau_a_ms: float = 100.0
    delta_a_mv: float = 2.0


@dataclass
class SynapseConfig:
    weight_exc_nA: float = 2.5
    weight_inh_nA: float = -3.0
    p_exc: float = 0.15
    p_inh: float = 0.10
    delay_min_ms: int = 1
    delay_max_ms: int = 5
    weight_jitter: float = 0.2  # relative
    # Phase 20: optional slow synaptic current (default off preserves legacy behavior).
    # When enabled, a fraction of each synapse weight is routed to an exponential slow state:
    #   slow_state[t] = slow_state[t-1]*exp(-dt/tau) + sum(increments arriving at t)
    # Increment on spike (charge-normalized by default, recommended):
    #   increment = w * fraction * (dt/tau)   [total charge = w*fraction*dt, spread over tau]
    # Raw (not normalized): increment = w * fraction  [total charge = w*fraction*tau, STRONG]
    # Raw mode can saturate networks; use only with explicit tuning/homeostasis.
    slow_exc_enabled: bool = False
    slow_exc_tau_ms: float = 100.0      # decay time constant for slow excitatory current
    slow_exc_fraction: float = 0.3       # fraction of exc synapse weight routed to slow channel
    slow_exc_charge_normalized: bool = True
    slow_inh_enabled: bool = False
    slow_inh_tau_ms: float = 50.0
    slow_inh_fraction: float = 0.0
    slow_inh_charge_normalized: bool = True

    # Backward-compatible aliases
    @property
    def weight_exc_mv(self):
        return self.weight_exc_nA

    @property
    def weight_inh_mv(self):
        return self.weight_inh_nA


@dataclass
class PlasticityConfig:
    """Optional synaptic plasticity rules.

    Default is disabled to preserve legacy simulator behavior.
    STDP is trace-based (online, local) and follows the standard pair-based form:
      pre-trace  decays with tau_plus_ms;  on pre spike  pre_trace += 1
      post-trace decays with tau_minus_ms; on post spike post_trace += 1
      on pre spike:  dW(post<-pre) += a_plus  * post_trace[post]
      on post spike: dW(post<-pre) -= a_minus * pre_trace[pre]
    Weights are clipped to [w_min, w_max] (same sign class as the synapse).
    This is a computational plasticity model, not a claim of biological completeness.
    """
    enabled: bool = False
    stdp_enabled: bool = True
    a_plus: float = 0.02
    a_minus: float = 0.024
    tau_plus_ms: float = 20.0
    tau_minus_ms: float = 20.0
    w_min_exc: float = 0.05
    w_max_exc: float = 6.0
    w_min_inh: float = -6.0
    w_max_inh: float = -0.05
    homeostatic_enabled: bool = False
    target_rate_hz: float = 8.0
    homeostatic_eta: float = 0.0005
    weight_decay: float = 0.0
    # Phase 17: optional persistence across trials (default False preserves legacy behavior)
    persistent_traces: bool = False
    # Phase 20: in-loop homeostatic intrinsic plasticity (threshold adaptation)
    homeostasis_in_loop: bool = False
    homeostasis_target_rate_hz: float = 5.0
    homeostasis_tau_rate_ms: float = 1000.0
    homeostasis_eta: float = 0.001
    homeostasis_min_offset_mv: float = -10.0
    homeostasis_max_offset_mv: float = 20.0


@dataclass
class StimulusConfig:
    """How linguistic input is injected into the network (internal to simulator)."""
    input_neurons: int = 32
    pulse_current_nA: float = 22.0
    pulse_width_ms: int = 20
    pulse_jitter_ms: int = 5
    background_rate_hz: float = 4.0
    background_weight_mv: float = 1.5
    # Encoder mapping control (controller-only metadata; never exported to decoder).
    # fixed_global: Phase 10 baseline (char-index structure global; projection varies with config.seed).
    # run_randomized_shared: mapping randomized per experiment run, shared across topologies in run.
    # topology_randomized: mapping randomized independently per topology.
    encoding_mode: str = "fixed_global"
    mapping_seed: int = 0


@dataclass
class TopologyConfig:
    """Network connectivity topology (default random preserves legacy behavior)."""
    mode: str = "random"  # random | clustered_ei
    n_clusters: int = 4
    intra_cluster_p_exc_mult: float = 2.5
    inter_cluster_p_exc_mult: float = 0.2
    intra_cluster_p_inh_mult: float = 1.0
    inter_cluster_p_inh_mult: float = 1.0


@dataclass
class NetworkConfig:
    n_excitatory: int = 120
    n_inhibitory: int = 30
    dt_ms: float = 1.0
    duration_ms: int = 400
    seed: int = 42
    model: str = "lif"  # lif | alif
    lif: LIFModelConfig = field(default_factory=LIFModelConfig)
    alif: ALIFModelConfig = field(default_factory=ALIFModelConfig)
    synapse: SynapseConfig = field(default_factory=SynapseConfig)
    stimulus: StimulusConfig = field(default_factory=StimulusConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    noise_std_mv: float = 0.8
    initial_v_jitter_mv: float = 3.0
    # Phase 17: optional state persistence across trials (defaults preserve legacy behavior)
    reset_state_each_trial: bool = True

    @property
    def n_total(self) -> int:
        return self.n_excitatory + self.n_inhibitory

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrialResult:
    """Full internal simulation result (NEVER given to decoder)."""
    trial_id: str
    stimulus: str
    stimulus_label: str
    config: Dict[str, Any]
    dt_ms: float
    duration_ms: int
    n_neurons: int
    neuron_types: np.ndarray  # 0=exc,1=inh
    spike_times_ms: List[np.ndarray]  # per neuron
    spike_counts: np.ndarray
    membrane_mv: np.ndarray  # (n_neurons, n_steps) downsampled/stored as configured
    input_current_nA: np.ndarray  # (n_neurons, n_steps)
    population_rate_hz: np.ndarray  # (n_steps,)
    lfp_proxy_mv: np.ndarray  # (n_steps,) mean membrane potential proxy
    time_ms: np.ndarray  # (n_steps,)
    metadata: Dict[str, Any]


class LinguisticEncoder:
    """Internal simulator encoder: maps text stimulus to input-current pattern.

    This is INSIDE the simulator boundary. The decoder must never see this mapping.

    Encoding modes (Phase 11):
    - fixed_global: Phase 10 baseline. Char-index structure is global/deterministic;
      projection varies with encoder seed (config.seed). Reproduces prior behavior.
    - run_randomized_shared: mapping randomized per experiment run (mapping_seed),
      shared across topologies within that run. Removes fixed global neuron-index signature.
    - topology_randomized: mapping randomized per topology (mapping_seed set per topology).
      Hardest condition: neuron-index assignment differs across topologies.
    """

    def __init__(self, n_input_neurons: int, seed: int = 0, mapping_seed: int = 0, encoding_mode: str = "fixed_global"):
        self.n_input_neurons = n_input_neurons
        self.seed = seed
        self.mapping_seed = mapping_seed
        self.encoding_mode = encoding_mode
        self._cache: Dict[str, np.ndarray] = {}

    def _stable_seed(self, stimulus: str) -> int:
        # For fixed_global keep Phase 10 behavior (projection tied to config/encoder seed).
        # For randomized modes tie projection to mapping_seed so mapping is fully controlled.
        base_seed = self.seed if self.encoding_mode == "fixed_global" else self.mapping_seed
        h = hashlib.sha256(f"{base_seed}|{stimulus}".encode("utf-8")).hexdigest()
        return int(h[:8], 16)

    def _char_indices(self, ch: str, i: int) -> List[int]:
        n = self.n_input_neurons
        if self.encoding_mode == "fixed_global":
            # Original Phase 10 deterministic char-index structure (global shortcut).
            return [(ord(ch) + i * 7) % n, (ord(ch) + i * 7 + 3) % n, (ord(ch) + i * 7 + 11) % n]
        # Randomized mapping: derive indices from mapping_seed + stimulus char/position.
        # This removes the globally fixed neuron-index signature.
        h = hashlib.sha256(f"{self.mapping_seed}|{ch}|{i}|char-index".encode("utf-8")).digest()
        vals = list(h)
        return [int(vals[0]) % n, int(vals[1]) % n, int(vals[2]) % n]

    def encode(self, stimulus: str, n_steps: int, dt_ms: float, cfg: StimulusConfig) -> np.ndarray:
        """Return input current matrix (n_total_input_neurons, n_steps) for the input group.

        Encoding is deterministic for a given (stimulus, seed/mapping_seed, mode) but produces a
        structured, distributed pattern (not a single-neuron lookup). Trial variability is added by
        the simulator (noise/jitter), not here.
        """
        rng = np.random.default_rng(self._stable_seed(stimulus))
        pattern = np.zeros((self.n_input_neurons, n_steps), dtype=np.float32)

        # Token/character features create a distributed code.
        tokens = list(stimulus.lower())
        if not tokens:
            tokens = [" "]
        # base vector from chars
        base = np.zeros(self.n_input_neurons, dtype=np.float32)
        for i, ch in enumerate(tokens):
            idxs = self._char_indices(ch, i)
            weights = [1.0, 0.5, 0.25]
            for idx, w in zip(idxs, weights):
                base[idx] += w
        # add stimulus-specific random projection (stable per stimulus/mapping)
        proj = rng.normal(0, 0.3, size=self.n_input_neurons).astype(np.float32)
        base = base + np.abs(proj)
        if base.max() > 0:
            base = base / base.max()

        # temporal pulses
        width = max(1, int(cfg.pulse_width_ms / dt_ms))
        gap = max(width, int((cfg.pulse_width_ms + 15) / dt_ms))
        onset = max(0, int(20 / dt_ms))
        for t_idx, ch in enumerate(tokens[: max(1, len(tokens))]):
            start = onset + t_idx * gap
            end = min(n_steps, start + width)
            if start >= n_steps:
                break
            # each token slightly modulates the base pattern
            char_gain = 0.6 + 0.4 * ((ord(ch) % 10) / 10.0)
            pattern[:, start:end] += (base * cfg.pulse_current_nA * char_gain)[:, None]

        # small tonic component for the whole stimulus
        pattern += (base * cfg.pulse_current_nA * 0.15)[:, None]
        return pattern


class Simulator:
    """Spiking neural network simulator (LIF/ALIF) with hidden internal state."""

    def __init__(self, config: NetworkConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self._build_network()

    def _model_params(self):
        if self.config.model == "alif":
            return self.config.alif
        return self.config.lif

    def _build_network(self) -> None:
        cfg = self.config
        n = cfg.n_total
        self.n = n
        self.neuron_types = np.zeros(n, dtype=np.int8)  # 0=exc,1=inh
        self.neuron_types[cfg.n_excitatory:] = 1

        mp = self._model_params()
        self.v = np.full(n, mp.v_rest_mv, dtype=np.float32)
        self.v += self.rng.normal(0, cfg.initial_v_jitter_mv, size=n).astype(np.float32)
        self.refractory_until = np.zeros(n, dtype=np.int32)
        self.adaptation = np.zeros(n, dtype=np.float32)  # for ALIF

        # connectivity: rows = post, cols = pre
        syn = cfg.synapse
        topo = getattr(cfg, 'topology', None)
        topo_mode = str(getattr(topo, 'mode', 'random')) if topo is not None else 'random'
        exc_idx = np.where(self.neuron_types == 0)[0]
        inh_idx = np.where(self.neuron_types == 1)[0]

        # Cluster assignments (used by clustered_ei; also exported for analysis)
        self.exc_cluster = np.zeros(len(exc_idx), dtype=np.int32)
        self.inh_cluster = np.zeros(len(inh_idx), dtype=np.int32)
        if topo_mode == 'clustered_ei' and topo is not None:
            n_clusters = max(1, int(getattr(topo, 'n_clusters', 4)))
            self.exc_cluster = np.arange(len(exc_idx), dtype=np.int32) % n_clusters
            self.inh_cluster = np.arange(len(inh_idx), dtype=np.int32) % n_clusters
            # map neuron index -> cluster id (-1 for none)
            neuron_cluster = np.full(n, -1, dtype=np.int32)
            neuron_cluster[exc_idx] = self.exc_cluster
            neuron_cluster[inh_idx] = self.inh_cluster
        else:
            neuron_cluster = np.full(n, -1, dtype=np.int32)

        # store synapses as list of (pre, post, weight, delay_steps)
        pre_list: List[int] = []
        post_list: List[int] = []
        w_list: List[float] = []
        d_list: List[int] = []
        delay_min = max(1, int(syn.delay_min_ms / cfg.dt_ms))
        delay_max = max(delay_min, int(syn.delay_max_ms / cfg.dt_ms))

        def _p(pre_i: int, post_i: int, base_p: float, is_exc_pre: bool) -> float:
            if topo_mode != 'clustered_ei' or topo is None:
                return base_p
            cpre = int(neuron_cluster[pre_i]); cpost = int(neuron_cluster[post_i])
            if cpre < 0 or cpost < 0:
                return base_p
            same = (cpre == cpost)
            if is_exc_pre:
                mult = float(getattr(topo, 'intra_cluster_p_exc_mult', 1.0)) if same else float(getattr(topo, 'inter_cluster_p_exc_mult', 1.0))
            else:
                mult = float(getattr(topo, 'intra_cluster_p_inh_mult', 1.0)) if same else float(getattr(topo, 'inter_cluster_p_inh_mult', 1.0))
            return float(np.clip(base_p * mult, 0.0, 1.0))

        for pre in exc_idx:
            if topo_mode == 'clustered_ei':
                probs = np.array([_p(int(pre), int(post), syn.p_exc, True) for post in range(n)], dtype=np.float32)
                targets = self.rng.random(n) < probs
            else:
                targets = self.rng.random(n) < syn.p_exc
            targets[pre] = False
            for post in np.where(targets)[0]:
                jitter = 1.0 + self.rng.normal(0, syn.weight_jitter)
                pre_list.append(int(pre))
                post_list.append(int(post))
                w_list.append(float(syn.weight_exc_mv * max(0.1, jitter)))
                d_list.append(int(self.rng.integers(delay_min, delay_max + 1)))

        for pre in inh_idx:
            if topo_mode == 'clustered_ei':
                probs = np.array([_p(int(pre), int(post), syn.p_inh, False) for post in range(n)], dtype=np.float32)
                targets = self.rng.random(n) < probs
            else:
                targets = self.rng.random(n) < syn.p_inh
            targets[pre] = False
            for post in np.where(targets)[0]:
                jitter = 1.0 + self.rng.normal(0, syn.weight_jitter)
                pre_list.append(int(pre))
                post_list.append(int(post))
                w_list.append(float(syn.weight_inh_mv * max(0.1, jitter)))
                d_list.append(int(self.rng.integers(delay_min, delay_max + 1)))

        self.syn_pre = np.asarray(pre_list, dtype=np.int32)
        self.syn_post = np.asarray(post_list, dtype=np.int32)
        self.syn_w = np.asarray(w_list, dtype=np.float32)
        self.syn_delay = np.asarray(d_list, dtype=np.int32)

        stim_cfg = cfg.stimulus
        mapping_seed = int(getattr(stim_cfg, "mapping_seed", 0))
        encoding_mode = str(getattr(stim_cfg, "encoding_mode", "fixed_global"))
        self.encoder = LinguisticEncoder(
            n_input_neurons=min(cfg.stimulus.input_neurons, cfg.n_excitatory),
            seed=cfg.seed,
            mapping_seed=mapping_seed,
            encoding_mode=encoding_mode,
        )
        self._build_synapse_index_maps()
        # Phase 17: optional persistent state/traces across trials
        self._persistent_pre_trace = np.zeros(n, dtype=np.float32)
        self._persistent_post_trace = np.zeros(n, dtype=np.float32)
        self._persistent_v = self.v.copy()
        self._persistent_refractory_until = self.refractory_until.copy()
        self._persistent_adaptation = self.adaptation.copy()

    def _build_synapse_index_maps(self) -> None:
        """Precompute synapse index lists for fast plasticity updates."""
        n = self.n
        outgoing: List[List[int]] = [[] for _ in range(n)]
        incoming: List[List[int]] = [[] for _ in range(n)]
        for idx in range(len(self.syn_pre)):
            pre = int(self.syn_pre[idx]); post = int(self.syn_post[idx])
            if 0 <= pre < n:
                outgoing[pre].append(idx)
            if 0 <= post < n:
                incoming[post].append(idx)
        self._outgoing_syn_idx = outgoing
        self._incoming_syn_idx = incoming

    def get_synaptic_weights(self) -> np.ndarray:
        """Return a copy of current synaptic weights (for analysis/tests)."""
        return self.syn_w.copy()

    def set_synaptic_weights(self, weights: np.ndarray) -> None:
        """Set synaptic weights (length must match synapses)."""
        w = np.asarray(weights, dtype=np.float32)
        if w.shape != self.syn_w.shape:
            raise ValueError(f"weights shape {w.shape} != {self.syn_w.shape}")
        self.syn_w = w.copy()

    def reset_state(self, reseed: Optional[int] = None) -> None:
        """Reset membrane/adaptation/refractory/traces to initial conditions.

        Does not change connectivity or synaptic weights.
        """
        rng = np.random.default_rng(self.config.seed if reseed is None else reseed)
        mp = self._model_params()
        n = self.n
        v = np.full(n, mp.v_rest_mv, dtype=np.float32)
        v += rng.normal(0, self.config.initial_v_jitter_mv, size=n).astype(np.float32)
        self._persistent_v = v
        self._persistent_refractory_until = np.zeros(n, dtype=np.int32)
        self._persistent_adaptation = np.zeros(n, dtype=np.float32)
        self._persistent_pre_trace = np.zeros(n, dtype=np.float32)
        self._persistent_post_trace = np.zeros(n, dtype=np.float32)

    def _background_input(self, n_steps: int) -> np.ndarray:
        """Poisson-like background synaptic input as current (n_total, n_steps)."""
        cfg = self.config
        rate_hz = cfg.stimulus.background_rate_hz
        p = rate_hz * (cfg.dt_ms / 1000.0)
        spikes = (self.rng.random((self.n, n_steps)) < p).astype(np.float32)
        return spikes * cfg.stimulus.background_weight_mv / max(cfg.lif.resistance_mohm, 1e-6)

    def run_trial(self, stimulus: str, trial_id: str, trial_seed: Optional[int] = None) -> TrialResult:
        cfg = self.config
        mp = self._model_params()
        dt = cfg.dt_ms
        n_steps = int(cfg.duration_ms / dt)
        n = self.n
        if trial_seed is None:
            # stable fallback
            h = hashlib.sha256(f"{cfg.seed}|{trial_id}|{stimulus}".encode("utf-8")).hexdigest()
            trial_seed = int(h[:8], 16)
        trial_rng = np.random.default_rng(trial_seed)

        # reset state with variability (or carry over if configured)
        if cfg.reset_state_each_trial:
            v = np.full(n, mp.v_rest_mv, dtype=np.float32)
            v += trial_rng.normal(0, cfg.initial_v_jitter_mv, size=n).astype(np.float32)
            refractory_until = np.zeros(n, dtype=np.int32)
            adaptation = np.zeros(n, dtype=np.float32)
        else:
            v = self._persistent_v.copy()
            refractory_until = self._persistent_refractory_until.copy()
            adaptation = self._persistent_adaptation.copy()

        # stimulus current for input neurons
        n_input = min(cfg.stimulus.input_neurons, cfg.n_excitatory)
        stim_input = self.encoder.encode(stimulus, n_steps, dt, cfg.stimulus)
        # trial-specific jitter: shift onset by +/- jitter
        jitter_steps = int(cfg.stimulus.pulse_jitter_ms / dt)
        if jitter_steps > 0:
            shift = int(trial_rng.integers(-jitter_steps, jitter_steps + 1))
            if shift != 0:
                stim_input = np.roll(stim_input, shift, axis=1)
                if shift > 0:
                    stim_input[:, :shift] = 0
                else:
                    stim_input[:, shift:] = 0
        # amplitude variability
        stim_input = stim_input * float(trial_rng.uniform(0.85, 1.15))

        ext = np.zeros((n, n_steps), dtype=np.float32)
        ext[:n_input, :] += stim_input

        # background
        rate_hz = cfg.stimulus.background_rate_hz * float(trial_rng.uniform(0.8, 1.2))
        p_bg = rate_hz * (dt / 1000.0)
        bg_spikes = (trial_rng.random((n, n_steps)) < p_bg).astype(np.float32)
        bg_current = bg_spikes * cfg.stimulus.background_weight_mv / max(mp.resistance_mohm, 1e-6)

        # delayed synaptic current buffer
        max_delay = int(self.syn_delay.max()) if len(self.syn_delay) else 1
        syn_buffer = np.zeros((max_delay + n_steps + 5, n), dtype=np.float32)

        # Phase 20: optional slow synaptic currents (default off)
        syn = cfg.synapse
        slow_exc_on = bool(getattr(syn, 'slow_exc_enabled', False) and getattr(syn, 'slow_exc_tau_ms', 0.0) > 0 and getattr(syn, 'slow_exc_fraction', 0.0) > 0)
        slow_inh_on = bool(getattr(syn, 'slow_inh_enabled', False) and getattr(syn, 'slow_inh_tau_ms', 0.0) > 0 and getattr(syn, 'slow_inh_fraction', 0.0) > 0)
        slow_exc_frac = float(np.clip(getattr(syn, 'slow_exc_fraction', 0.0), 0.0, 1.0))
        slow_inh_frac = float(np.clip(getattr(syn, 'slow_inh_fraction', 0.0), 0.0, 1.0))
        if slow_exc_on:
            slow_exc_buf = np.zeros((max_delay + n_steps + 5, n), dtype=np.float32)
            slow_exc_state = np.zeros(n, dtype=np.float32)
            slow_exc_tau = max(float(syn.slow_exc_tau_ms), 1e-6)
            slow_exc_decay = float(np.exp(-dt / slow_exc_tau))
            # charge-normalized increment preserves total charge per spike: w*frac*dt
            slow_exc_norm = (dt / slow_exc_tau) if bool(getattr(syn, 'slow_exc_charge_normalized', True)) else 1.0
        else:
            slow_exc_buf = None; slow_exc_state = None; slow_exc_decay = 1.0; slow_exc_norm = 1.0
        if slow_inh_on:
            slow_inh_buf = np.zeros((max_delay + n_steps + 5, n), dtype=np.float32)
            slow_inh_state = np.zeros(n, dtype=np.float32)
            slow_inh_tau = max(float(syn.slow_inh_tau_ms), 1e-6)
            slow_inh_decay = float(np.exp(-dt / slow_inh_tau))
            slow_inh_norm = (dt / slow_inh_tau) if bool(getattr(syn, 'slow_inh_charge_normalized', True)) else 1.0
        else:
            slow_inh_buf = None; slow_inh_state = None; slow_inh_decay = 1.0; slow_inh_norm = 1.0

        spike_times: List[List[float]] = [[] for _ in range(n)]
        spike_counts = np.zeros(n, dtype=np.int32)
        v_trace = np.zeros((n, n_steps), dtype=np.float32)
        i_trace = np.zeros((n, n_steps), dtype=np.float32)
        pop_rate = np.zeros(n_steps, dtype=np.float32)

        # Optional STDP traces (transient per trial by default; weights persist on self.syn_w)
        pl = cfg.plasticity
        stdp_on = bool(pl.enabled and pl.stdp_enabled and len(self.syn_pre) > 0)
        if stdp_on:
            if pl.persistent_traces:
                pre_trace = self._persistent_pre_trace.copy()
                post_trace = self._persistent_post_trace.copy()
            else:
                pre_trace = np.zeros(n, dtype=np.float32)
                post_trace = np.zeros(n, dtype=np.float32)
            decay_pre = float(np.exp(-dt / max(pl.tau_plus_ms, 1e-6)))
            decay_post = float(np.exp(-dt / max(pl.tau_minus_ms, 1e-6)))
            # sign/clip per synapse (exc/inh)
            is_exc_pre = self.neuron_types[self.syn_pre] == 0
            w_min = np.where(is_exc_pre, pl.w_min_exc, pl.w_min_inh).astype(np.float32)
            w_max = np.where(is_exc_pre, pl.w_max_exc, pl.w_max_inh).astype(np.float32)
            weight_updates_count = 0
        else:
            pre_trace = post_trace = None
            weight_updates_count = 0

        # Phase 20: in-loop homeostatic threshold adaptation
        homeo_on = bool(getattr(pl, 'homeostasis_in_loop', False))
        if homeo_on:
            homeo_rate_trace = np.zeros(n, dtype=np.float32)
            homeo_offset = np.zeros(n, dtype=np.float32)
            homeo_decay = float(np.exp(-dt / max(float(getattr(pl,'homeostasis_tau_rate_ms',1000.0)), 1e-6)))
            homeo_eta = float(getattr(pl,'homeostasis_eta',0.001))
            homeo_target = float(getattr(pl,'homeostasis_target_rate_hz',5.0))
            homeo_min = float(getattr(pl,'homeostasis_min_offset_mv',-10.0))
            homeo_max = float(getattr(pl,'homeostasis_max_offset_mv',20.0))
        else:
            homeo_rate_trace = None; homeo_offset = None

        for t in range(n_steps):
            t_ms = t * dt
            i_syn = syn_buffer[t]
            i_slow = 0.0
            if slow_exc_on:
                slow_exc_state = slow_exc_state * slow_exc_decay + slow_exc_buf[t]
                i_slow = i_slow + slow_exc_state
            if slow_inh_on:
                slow_inh_state = slow_inh_state * slow_inh_decay + slow_inh_buf[t]
                i_slow = i_slow + slow_inh_state
            i_total = i_syn + ext[:, t] + bg_current[:, t] + i_slow
            i_trace[:, t] = i_total

            not_ref = refractory_until <= t
            noise = trial_rng.normal(0, cfg.noise_std_mv, size=n).astype(np.float32)
            # LIF / ALIF update
            is_alif = cfg.model == "alif"
            v_thresh_eff = mp.v_thresh_mv + (adaptation if is_alif else 0.0)
            if homeo_on:
                v_thresh_eff = v_thresh_eff + homeo_offset
            dv = (-(v - mp.v_rest_mv) + mp.resistance_mohm * i_total + noise) / mp.tau_m_ms * dt
            v = np.where(not_ref, v + dv, v)

            # spikes
            spiked = (v >= v_thresh_eff) & not_ref
            spike_idx = np.where(spiked)[0]

            # Phase 20: in-loop homeostatic threshold adaptation
            if homeo_on:
                spiked_f = spiked.astype(np.float32)
                homeo_rate_trace = homeo_rate_trace * homeo_decay + spiked_f * (1.0 - homeo_decay)
                rate_hz_est = homeo_rate_trace * (1000.0 / dt)
                homeo_offset = np.clip(homeo_offset + homeo_eta * (rate_hz_est - homeo_target) * (dt / 1.0), homeo_min, homeo_max)
            if len(spike_idx):
                for ni in spike_idx:
                    spike_times[ni].append(float(t_ms))
                spike_counts[spike_idx] += 1
                v[spike_idx] = mp.v_reset_mv
                ref_steps = max(1, int(mp.t_ref_ms / dt))
                refractory_until[spike_idx] = t + ref_steps
                if is_alif:
                    adaptation[spike_idx] += float(getattr(mp, "delta_a_mv", 2.0))

                # STDP (trace-based, online local rule)
                if stdp_on:
                    # decay traces first
                    pre_trace *= decay_pre
                    post_trace *= decay_post
                    # pre spikes: potentiate outgoing synapses according to recent post activity
                    for pre in spike_idx:
                        out_idx = self._outgoing_syn_idx[pre]
                        if out_idx:
                            post_ids = self.syn_post[out_idx]
                            dw = pl.a_plus * post_trace[post_ids]
                            if np.any(dw != 0):
                                self.syn_w[out_idx] = np.clip(self.syn_w[out_idx] + dw, w_min[out_idx], w_max[out_idx])
                                weight_updates_count += len(out_idx)
                    # post spikes: depress incoming synapses according to recent pre activity
                    for post in spike_idx:
                        in_idx = self._incoming_syn_idx[post]
                        if in_idx:
                            pre_ids = self.syn_pre[in_idx]
                            dw = -pl.a_minus * pre_trace[pre_ids]
                            if np.any(dw != 0):
                                self.syn_w[in_idx] = np.clip(self.syn_w[in_idx] + dw, w_min[in_idx], w_max[in_idx])
                                weight_updates_count += len(in_idx)
                    # then increment traces for spikes that occurred now
                    pre_trace[spike_idx] += 1.0
                    post_trace[spike_idx] += 1.0
                # propagate synaptic events
                # select synapses whose pre neuron spiked
                # (for small networks this mask is fine)
                if len(self.syn_pre):
                    mask = np.isin(self.syn_pre, spike_idx)
                    if np.any(mask):
                        post = self.syn_post[mask]
                        w = self.syn_w[mask]
                        dly = self.syn_delay[mask]
                        targets_t = t + dly
                        valid = targets_t < syn_buffer.shape[0]
                        tv = targets_t[valid]; pv = post[valid]; wv = w[valid]
                        if slow_exc_on or slow_inh_on:
                            is_exc_syn = self.neuron_types[self.syn_pre[mask]][valid] == 0
                            # fast component
                            fast_w = wv.copy()
                            if slow_exc_on:
                                exc_mask = is_exc_syn
                                if np.any(exc_mask):
                                    fast_w = fast_w.copy()
                                    fast_w[exc_mask] = wv[exc_mask] * (1.0 - slow_exc_frac)
                                    np.add.at(slow_exc_buf, (tv[exc_mask], pv[exc_mask]), wv[exc_mask] * slow_exc_frac * slow_exc_norm)
                            if slow_inh_on:
                                inh_mask = ~is_exc_syn
                                if np.any(inh_mask):
                                    fast_w = fast_w.copy() if not (slow_exc_on and np.any(is_exc_syn)) else fast_w
                                    fast_w[inh_mask] = wv[inh_mask] * (1.0 - slow_inh_frac)
                                    np.add.at(slow_inh_buf, (tv[inh_mask], pv[inh_mask]), wv[inh_mask] * slow_inh_frac * slow_inh_norm)
                            np.add.at(syn_buffer, (tv, pv), fast_w)
                        else:
                            np.add.at(syn_buffer, (tv, pv), wv)
            elif stdp_on:
                # no spikes: decay traces
                pre_trace *= decay_pre
                post_trace *= decay_post

            # adaptation decay
            if is_alif:
                tau_a = float(getattr(mp, "tau_a_ms", 100.0))
                adaptation = adaptation * np.exp(-dt / max(tau_a, 1e-6))

            v_trace[:, t] = v
            pop_rate[t] = len(spike_idx) / n / (dt / 1000.0)

        time_ms = np.arange(n_steps, dtype=np.float32) * dt
        lfp_proxy = v_trace.mean(axis=0).astype(np.float32)

        # Persist state/traces for next trial if configured
        self._persistent_v = v.copy()
        self._persistent_refractory_until = refractory_until.copy()
        self._persistent_adaptation = adaptation.copy()
        if stdp_on and pre_trace is not None and post_trace is not None:
            self._persistent_pre_trace = pre_trace.copy()
            self._persistent_post_trace = post_trace.copy()

        # small sampled edge list for visualization only (never exported to decoder)
        viz_edges = []
        max_edges = 400
        if len(self.syn_pre) > 0:
            step_e = max(1, len(self.syn_pre) // max_edges)
            for idx in range(0, len(self.syn_pre), step_e):
                viz_edges.append([int(self.syn_pre[idx]), int(self.syn_post[idx]), float(self.syn_w[idx])])

        return TrialResult(
            trial_id=trial_id,
            stimulus=stimulus,
            stimulus_label=stimulus,  # label used by controller
            config=cfg.to_dict(),
            dt_ms=dt,
            duration_ms=cfg.duration_ms,
            n_neurons=n,
            neuron_types=self.neuron_types.copy(),
            spike_times_ms=[np.asarray(st, dtype=np.float32) for st in spike_times],
            spike_counts=spike_counts.copy(),
            membrane_mv=v_trace,
            input_current_nA=i_trace,
            population_rate_hz=pop_rate,
            lfp_proxy_mv=lfp_proxy,
            time_ms=time_ms,
            metadata={
                "model": cfg.model,
                "seed": cfg.seed,
                "trial_seed": trial_seed,
                "n_exc": cfg.n_excitatory,
                "n_inh": cfg.n_inhibitory,
                "n_synapses": int(len(self.syn_pre)),
                "viz_edges_sample": viz_edges,
                "encoding_mode": str(getattr(cfg.stimulus, "encoding_mode", "fixed_global")),
                "mapping_seed": int(getattr(cfg.stimulus, "mapping_seed", 0)),
                "plasticity_enabled": bool(stdp_on),
                "weight_mean": float(np.mean(self.syn_w)) if len(self.syn_w) else 0.0,
                "weight_std": float(np.std(self.syn_w)) if len(self.syn_w) else 0.0,
                "weight_updates_count": int(weight_updates_count),
                "reset_state_each_trial": bool(getattr(cfg, 'reset_state_each_trial', True)),
                "persistent_traces": bool(getattr(pl, 'persistent_traces', False)),
                "slow_exc_enabled": bool(slow_exc_on),
                "slow_inh_enabled": bool(slow_inh_on),
                "homeostasis_in_loop": bool(homeo_on),
                "topology_mode": str(getattr(getattr(cfg, 'topology', None), 'mode', 'random')),
                "homeostasis_offset_mean_mv": float(np.mean(homeo_offset)) if homeo_on else 0.0,
                "homeostasis_offset_max_mv": float(np.max(homeo_offset)) if homeo_on else 0.0,
            },
        )
