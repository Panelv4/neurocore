# Phase 12 Stimulus Design

## Purpose

Phase 11 used 10 stimuli (`cat,dog,sun,car,tree,book,fish,bird,hand,rain`) with mixed lengths (3 and 4 chars) and different character compositions/gains. The Phase 12 audit showed this makes length and simple char statistics strong confounds. Phase 12 uses controlled stimulus sets to test whether population-level decoding survives these controls.

## Stimulus sets

### S0_original (reference, Phase 11)
`cat, dog, sun, car, tree, book, fish, bird, hand, rain`
- 10 classes, balanced.
- Length mixed: 4×3-char, 6×4-char.
- sum_gain range: 1.96 (dog) to 3.08 (book/bird).
- Confound: length and char composition both vary.

### S1_length_matched (length control)
`bark, clam, dune, frog, hawk, limp, nest, pond, reef, swim`
- 10 classes, balanced, all length 4.
- sum_gain range: 2.52 (pond) to 3.72 (clam) — still varies (char identity/gain confound remains).
- Unique chars: 3 (reef) or 4 (others).
- Controls length; does NOT control char composition/gain/order.

### S2_anagram_order (composition+gain control)
`tops, stop, pots, opts, post, spot, ptos, tpos, opst, sotp`
- 10 classes, balanced, all length 4.
- Same char multiset: {o,p,s,t} (frequency identical).
- Same sum_gain: 2.96 for all.
- Same mean_gain/std_gain/unique_chars/mean_ord.
- Only character order differs.
- Controls length, char frequency, char-gain sum, unique count. Tests order sensitivity.

## Matching procedure

- Length: exact match within S1 and S2.
- Character frequency: exact match within S2 (same multiset).
- Gain: deterministic from `char_gain = 0.6 + 0.4 * ((ord(ch) % 10) / 10.0)` (engine code). S2 has identical gains by construction.
- S1 gain not matched (documented); input-statistics baseline used to measure residual confound.

## What is NOT controlled

- S1 does not match char identity/frequency/gain across stimuli (only length).
- S2 does not control for the fact that the encoder uses position index `i` in char-index mapping (fixed_global) and in randomized mapping hash; order is therefore visible to the encoder by design. The question is whether this order signal survives into population-invariant neural features and cross-topology generalization.
- Semantic content is meaningless (synthetic strings/words); no semantic claim.

## Input-statistics baseline (diagnostic, no neural simulation)

Features computed from stimulus string only:
- `coarse`: [length, sum_gain, mean_gain, std_gain, unique_chars, mean_ord] (6 dims)
- `charfreq`: coarse + 26-dim char frequency (32 dims)
- `full_order`: charfreq + 8 per-position char ordinals (40 dims)

Results (20 trials/stim, 60/40 train/test, softmax):
- S0: coarse=1.000, charfreq=1.000, full_order=1.000
- S1: coarse=0.900, charfreq=1.000, full_order=1.000
- S2: coarse=0.100 (chance), charfreq=0.100 (chance), full_order=1.000

Interpretation: S0/S1 are fully identifiable from simple input statistics. S2 is identifiable only by order-sensitive stats; coarse/charfreq baselines are at chance as intended.
