# Phase 20 Design Notes (mechanisms implemented)

All mechanisms are **opt-in** and default-off/default-preserving. Existing configs/tests remain valid.

## 1. Slow synaptic current (current-based exponential)

**Motivation:** fast 1-step synaptic buffer cannot sustain recurrent activity after stimulus offset. A slow decay state provides temporal integration.

**Model (per neuron):**
- On presynaptic spike arriving at post neuron: `slow_buf[t_post] += w * fraction * norm`
- State update each step: `I_slow = I_slow * exp(-dt/tau) + slow_buf[t]`
- Total input: `I_total = I_fast_buffer + I_slow + I_ext + I_bg + noise_term_current`

**Normalization:** `norm = dt/tau` when `slow_*_charge_normalized=True` (default). This preserves total charge per spike (`w*fraction*dt`) while spreading it over `tau`. Raw mode (`norm=1`) gives integrated charge `w*fraction*tau` (much stronger; can saturate; requires tuning).

**Scope/limits:** current-based exponential (AMPA+slow-current decomposition), NOT voltage-dependent NMDA conductance (no Mg2+ block, no voltage dependence). Both exc and inh channels supported.

## 2. In-loop homeostatic threshold adaptation

**Motivation:** stabilize firing rates / prevent runaway saturation.

**Model (per neuron):**
- `rate_trace = rate_trace * exp(-dt/tau_rate) + spike * (1-exp(-dt/tau_rate))`
- `rate_hz_est = rate_trace * 1000/dt`
- `offset += eta * (rate_hz_est - target_hz) * dt` (clipped to [min,max])
- effective threshold: `v_thresh_eff = v_thresh + adaptation_alif + offset`

**Scope/limits:** intrinsic threshold plasticity (homeostatic). Not synaptic scaling. Offset resets per trial (not persisted across trials in this pass). Acts within trial.

## 3. Clustered E/I topology

**Motivation:** attractor candidate structures require non-random recurrent organization.

**Model:** excitatory and inhibitory neurons assigned round-robin to `n_clusters`. Connection probability = `base_p * intra_mult` for same cluster, `base_p * inter_mult` for different clusters (clipped to [0,1]). Default mode `random` reproduces legacy behavior.

**Scope/limits:** simple block/cluster multiplier topology. No distance-dependent geometry, no Dale-law changes, no learned structure.

## 4. Backward compatibility

- `SynapseConfig` new fields default to disabled.
- `PlasticityConfig.homeostasis_in_loop` defaults False.
- `TopologyConfig.mode` defaults `random`.
- `NetworkConfig.topology` defaults to `TopologyConfig()`.
- Existing tests: 39 passed before changes, 46 passed after (39 existing + 7 new).

## 5. Rejected / not claimed

- No claim of biological NMDA equivalence (current-based approximation only).
- No claim of stable selective attractor memory demonstrated (experiments show persistent non-selective/global regimes or decay depending on params).
- No claim of human-like memory.
