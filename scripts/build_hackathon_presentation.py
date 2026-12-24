#!/usr/bin/env python3
"""Build NEUROCORE_HACKATHON_PRESENTATION.pptx (14 slides) from the REAL generated
plots and REAL numbers in artifacts/hackathon/.

High-school accessible language; every experiment slide carries the verbatim
synthetic-data disclaimer; no claim of brain recreation or biological validation;
contradicting results are shown, not hidden.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/build_hackathon_presentation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "artifacts" / "hackathon" / "plots"
REPL = ROOT / "artifacts" / "hackathon" / "label_shuffle_replication" / "plots"
FL = ROOT / "artifacts" / "hackathon" / "feedback_limited" / "plots"
OUT = ROOT / "NEUROCORE_HACKATHON_PRESENTATION.pptx"

DISCLAIMER = ("All experiments use synthetic spiking-network data. "
              "No real EEG or biological neural recordings were used or validated.")

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
ACCENT = RGBColor(0xC0, 0x39, 0x2B)
GRAY = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF2, 0xF4, 0xF7)

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def add_disclaimer(slide) -> None:
    """Verbatim disclaimer footer."""
    tb = slide.shapes.add_textbox(Inches(0.4), Inches(7.02), Inches(12.5), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    run = p.add_run()
    run.text = DISCLAIMER
    run.font.size = Pt(10)
    run.font.italic = True
    run.font.color.rgb = ACCENT


def add_title_bar(slide, title: str, kicker: str = "") -> None:
    bar = slide.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(1.0))  # rectangle
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tf = bar.text_frame
    tf.margin_left = Inches(0.45)
    tf.margin_top = Inches(0.10)
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = WHITE
    if kicker:
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = kicker
        r2.font.size = Pt(13)
        r2.font.color.rgb = RGBColor(0xD5, 0xDE, 0xEA)


def add_bullets(slide, bullets, left, top, width, height, size=16) -> None:
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    first = True
    for item in bullets:
        if isinstance(item, tuple):
            text, lvl, bold = item
        else:
            text, lvl, bold = item, 0, False
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        r = p.add_run()
        r.text = ("• " if lvl == 0 else "– ") + text
        r.font.size = Pt(size if lvl == 0 else size - 2)
        r.font.bold = bold
        r.font.color.rgb = NAVY if bold else RGBColor(0x22, 0x22, 0x22)
        p.space_after = Pt(6)


def add_image_fit(slide, path: Path, left, top, max_w, max_h) -> None:
    """Insert image scaled to fit the box, preserving aspect ratio, centered."""
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    x = left + int((max_w - w) / 2)
    y = top + int((max_h - h) / 2)
    slide.shapes.add_picture(str(path), x, y, width=w, height=h)


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def note(slide, text: str) -> None:
    tb = slide.shapes.add_textbox(Inches(0.45), Inches(6.55), Inches(12.4), Inches(0.42))
    p = tb.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = ACCENT


def build() -> Path:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    # ---- 1. Title ----
    s = blank(prs)
    bar = s.shapes.add_shape(1, 0, 0, SLIDE_W, Inches(3.4))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    tb = s.shapes.add_textbox(Inches(0.7), Inches(0.75), Inches(12.0), Inches(2.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = "Can a Biologically Plausible Learning Rule Compete with Supervised Learning?"
    r.font.size = Pt(34)
    r.font.bold = True
    r.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = ("Neurocore hackathon: a controlled spiking-network experiment "
               "with honest negative results")
    r2.font.size = Pt(18)
    r2.font.color.rgb = RGBColor(0xD5, 0xDE, 0xEA)
    add_bullets(s, [
        "The question: reward-modulated learning (scalar feedback, online) vs ordinary "
        "supervised training — same data, same features, same splits",
        "5+20+8 seeds across three experiments · 12 methods · automated leakage checks · "
        "preregistered protocols",
        "Headline: reward learning works — but supervised won every accuracy contest, "
        "including with only 10 labels",
    ], Inches(0.7), Inches(3.7), Inches(12.0), Inches(2.6), size=17)
    add_disclaimer(s)

    # ---- 2. The question ----
    s = blank(prs)
    add_title_bar(s, "The Question", "Why would anyone want a slower, weaker learner?")
    add_bullets(s, [
        ("Brains cannot run backpropagation.", 0, True),
        "Real neurons only get a global 'something went well / badly' signal — like a "
        "reward — not per-synapse error messages",
        ("Reward-modulated learning is a leading candidate for how real circuits learn:", 0, True),
        ("each prediction gets a scalar reward (+1 / −1); the reward scales each "
         "synapse's update", 1, False),
        ("Question we tested: with the SAME labeled examples, can this rule keep up with "
         "supervised gradient descent?", 0, True),
        "If it can't even tie under fair conditions, the biological story needs work — "
        "so we ran the test and report what happened",
    ], Inches(0.5), Inches(1.25), Inches(12.3), Inches(5.2), size=17)
    add_disclaimer(s)

    # ---- 3. How the experiment works ----
    s = blank(prs)
    add_title_bar(s, "How the Experiment Works", "10 synthetic words → spiking network → "
                                                  "decoder → score")
    add_bullets(s, [
        ("Stimuli: 10 length-matched synthetic 'words' (chance = 10% = 0.10)", 0, True),
        ("Simulator: 100 leaky integrate-and-fire neurons (80 excitory, 20 inhibitory), "
         "300 ms per trial, noise, no plasticity during simulation", 0, False),
        ("Features: firing activity of each neuron, indexed by neuron identity", 0, False),
        ("Two encoder settings:", 0, True),
        ("A · fixed_global — same encoder wiring everywhere (the easy, 'cheaty' world)",
         1, False),
        ("B · topology_randomized — encoder wiring REMAPPED with a secret seed "
         "(the fair world)", 1, False),
        ("Evaluation: within-config (train and test share wiring) and held-out-config "
         "(test wiring differs)", 0, False),
        ("Metrics: balanced accuracy (primary), macro-F1, per-class precision/recall; "
         "seed-level paired bootstrap confidence intervals", 0, False),
    ], Inches(0.5), Inches(1.25), Inches(12.3), Inches(5.2), size=15)
    add_disclaimer(s)

    # ---- 4. The data (disclaimer slide) ----
    s = blank(prs)
    add_title_bar(s, "What the Data Is — and Is Not", "Read this before any number below")
    box = s.shapes.add_shape(1, Inches(0.6), Inches(1.5), Inches(12.1), Inches(1.5))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = ACCENT
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.3)
    tf.margin_top = Inches(0.2)
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = DISCLAIMER
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = ACCENT
    add_bullets(s, [
        ("Why synthetic? Ground truth is fully known — we can PROVE when a model cheats.",
         0, True),
        "Every trial carries an invisible label tag; a gateway assertion checks it before "
        "any model sees the data (passed on 14,000+ trials)",
        ("What synthetic CAN'T show: anything about real brains, real EEG, or clinical "
         "use. Those claims are not made anywhere in this submission.", 0, True),
        "All figures in this deck are generated from committed CSVs — no hand-drawn plots",
    ], Inches(0.5), Inches(3.3), Inches(12.3), Inches(3.2), size=16)
    add_disclaimer(s)

    # ---- 5. Protocol & controls ----
    s = blank(prs)
    add_title_bar(s, "Protocol & Controls", "Frozen before execution — nothing changed "
                                            "after seeing results")
    add_bullets(s, [
        ("Preregistered protocol (EXPERIMENT_PROTOCOL.md):", 0, True),
        ("5 seeds · 2 encodings · 5 conditions · 12 methods = 600 evaluated cells, "
         "0 failures", 1, False),
        ("12 methods include every control we could think of:", 0, True),
        ("random & majority (chance baselines) · label-shuffle (does the pipeline "
         "cheat?)", 1, False),
        ("reward_shuffled (real rewards, wrong order) · reward_zero (no signal at all)",
         1, False),
        ("supervised softmax & MLP · rate-centroid · 5 reward variants", 1, False),
        ("Validity results: random = 0.09 (CI contains 0.10) · majority = 0.100 · "
         "shuffled ≈ chance · zero ≈ chance · leakage assertions all passed",
         0, True),
    ], Inches(0.5), Inches(1.25), Inches(12.3), Inches(5.2), size=16)
    add_disclaimer(s)

    # ---- 6. Main result ----
    s = blank(prs)
    add_title_bar(s, "Main Result: Supervised Won — Every Time",
                  "Balanced accuracy, mean ± SD over 5 seeds (chance = 0.10)")
    add_image_fit(s, PLOTS / "fig1_primary_comparison.png",
                  Inches(0.4), Inches(1.15), Inches(7.6), Inches(5.3))
    add_bullets(s, [
        ("A · within: softmax 0.997 vs reward 0.906", 0, True),
        ("A · held-out: 0.820 vs 0.762", 0, True),
        ("B · within: 0.997 vs 0.916", 0, True),
        ("B · held-out: BOTH ≈ chance (0.136 vs 0.102)", 0, True),
        ("Paired differences reward − softmax: −0.091, −0.058, −0.081, "
         "−0.034 — CIs exclude 0 in 3 of 4 cells", 0, False),
        ("Preregistered rule (need CI above 0 in ≥2 cells): NOT MET → "
         "\"no advantage demonstrated\"", 0, True),
        ("Honest counterweight: reward beat random by +0.67…+0.82 (CI excludes 0, "
         "5/5 seeds) — it really learns)", 0, False),
    ], Inches(8.2), Inches(1.2), Inches(4.7), Inches(5.3), size=14)
    add_disclaimer(s)

    # ---- 7. Controls & ablations ----
    s = blank(prs)
    add_title_bar(s, "Controls & Ablations: Trust the Verdict",
                  "If any control had failed, we would not trust the headline")
    add_image_fit(s, PLOTS / "fig3_reward_ablation.png",
                  Inches(0.4), Inches(1.15), Inches(7.6), Inches(5.3))
    add_bullets(s, [
        ("reward_shuffled ≈ chance: shuffling the reward sequence destroys learning → "
         "the contingency is what matters", 0, True),
        ("reward_zero ≈ chance: no signal, no learning (frozen weights)", 0, True),
        ("×5 training passes: +0.045 within-config, no held-out gain — still < supervised",
         0, False),
        ("Hint term (small supervised shove): CIs include 0 everywhere → "
         "not clearly helpful", 0, False),
        ("Removing test-time exploration (greedy): +0.041 [0.031, 0.052] — "
         "exploration cost ~4 points", 0, False),
        ("Shuffled training labels (control): ≈ chance — the pipeline does not leak",
         0, True),
    ], Inches(8.2), Inches(1.2), Inches(4.7), Inches(5.3), size=14)
    add_disclaimer(s)

    # ---- 8. Encoder shortcut ----
    s = blank(prs)
    add_title_bar(s, "The Big Diagnostic: an Encoder Shortcut",
                  "Why B · held-out is chance for EVERYONE")
    add_image_fit(s, PLOTS / "fig5_shortcut_sensitivity.png",
                  Inches(0.4), Inches(1.15), Inches(7.2), Inches(5.3))
    add_bullets(s, [
        ("The encoder indexed neurons by physical identity → models could memorize "
         "«which hardware unit fires»", 0, True),
        ("Control: remap the encoder wiring with a secret seed (B · topology_randomized)",
         0, True),
        ("Result: EVERY method collapses to chance — softmax 0.820 → 0.136, "
         "reward 0.762 → 0.102, MLP 0.171, rate-centroid 0.090", 0, True),
        ("Interpretation: the shortcut lives in the shared input pipeline, not in any "
         "one learner — nobody cheated, the task was too easy", 0, False),
        ("Consequence we accept: within-config scores are OPTIMISTIC; we do not claim "
         "generalization across wiring changes", 0, True),
    ], Inches(7.8), Inches(1.2), Inches(5.1), Inches(5.3), size=14)
    add_disclaimer(s)

    # ---- 9. Label-shuffle anomaly ----
    s = blank(prs)
    add_title_bar(s, "Mystery Solved: the Label-Shuffle Anomaly (20 seeds)",
                  "Original control said 0.171 vs chance 0.10 — was it a bug?")
    add_image_fit(s, REPL / "repl_fig1_distributions.png",
                  Inches(0.4), Inches(1.15), Inches(7.9), Inches(3.1))
    add_image_fit(s, REPL / "repl_fig2_mechanism.png",
                  Inches(0.4), Inches(4.3), Inches(7.9), Inches(2.2))
    add_bullets(s, [
        ("20-seed replication, identical pipeline (original 5 seeds reproduce EXACTLY)",
         0, True),
        ("Anomaly cell now: 0.108 [0.072, 0.144], p = 0.66 → small-n noise, not a bug",
         0, True),
        ("Mechanism: shuffled labels → random cluster→label mappings; per-seed accuracy "
         "predicted from purity + fixed points (ρ = 0.70–0.91)", 0, False),
        ("At n=5 one lucky seed gave 0.171; at n=20 it vanishes", 0, True),
        ("We published this openly instead of quietly deleting the odd control value",
         0, False),
    ], Inches(8.4), Inches(1.2), Inches(4.5), Inches(5.3), size=13)
    add_disclaimer(s)

    # ---- 10. Feedback-limited ----
    s = blank(prs)
    add_title_bar(s, "The Fair Fight: Only 10–100 Labels (8 seeds)",
                  "Where reward learning was supposed to win")
    add_image_fit(s, FL / "flfig1_budget_curves.png",
                  Inches(0.4), Inches(1.15), Inches(8.3), Inches(4.0))
    add_bullets(s, [
        ("Same few labeled examples for every method; reward sees each label ONCE as "
         "feedback", 0, True),
        ("Supervised with just 10 labels: 0.903 (A·within). Reward with 10: 0.221",
         0, True),
        ("Reward scales smoothly: 0.22 → 0.78 (10 → 100 labels) and beats random at "
         "every budget (CI excludes 0)", 0, False),
        ("But reward − supervised is negative with CIs excluding 0 in ALL 15 "
         "decodable-cell contrasts (0/8 seeds positive)", 0, True),
        ("Verdict (preregistered): NO feedback-limited advantage demonstrated",
         0, True),
    ], Inches(8.8), Inches(1.2), Inches(4.1), Inches(4.4), size=13)
    add_image_fit(s, FL / "flfig2_paired_contrast.png",
                  Inches(0.4), Inches(5.25), Inches(8.3), Inches(1.35))
    add_disclaimer(s)

    # ---- 11. Feedback vs compute ----
    s = blank(prs)
    add_title_bar(s, "Equal Labels ≠ Equal Compute",
                  "We report both — never conflate them")
    add_image_fit(s, FL / "flfig3_budget_accounting.png",
                  Inches(0.6), Inches(1.3), Inches(6.2), Inches(5.0))
    add_bullets(s, [
        ("Feedback events: identical by design (10 or 100 labeled examples for both "
         "methods)", 0, True),
        ("Computational exposures:", 0, True),
        ("reward: each example touched ONCE (10 → 100 updates)", 1, False),
        ("supervised: 500 full-batch passes over the same examples "
         "(5,000 → 50,000 updates — 500× more)", 1, False),
        ("So supervised's win is partly a compute win — disclosed on every table",
         0, True),
        ("The open question for future work: compute-matched curves (equal exposures)",
         0, False),
        ("Why not run it now? It was not preregistered — changing plans mid-study is "
         "how bias creeps in", 0, False),
    ], Inches(7.1), Inches(1.3), Inches(5.8), Inches(5.2), size=15)
    add_disclaimer(s)

    # ---- 12. What failed / honest negatives ----
    s = blank(prs)
    add_title_bar(s, "What Failed — Reported, Not Hidden",
                  "The results that did not go our way")
    add_bullets(s, [
        ("1. Reward never beat supervised — not once, at any budget, in any decodable "
         "cell (preregistered criterion: not met)", 0, True),
        ("2. No method generalized across encoder-wiring changes — the shortcut was in "
         "the pipeline (B · held-out = chance for all)", 0, True),
        ("3. The noise manipulation was too weak to conclude anything "
         "(|slope| ≤ 0.005 per mV) — we call it INSENSITIVE, not 'robust'",
         0, True),
        ("4. An odd control value (0.171) turned out to be small-n noise — resolved "
         "with 20 seeds and a mechanism analysis", 0, True),
        ("5. The supervised 'hint' inside the reward rule added nothing detectable",
         0, True),
        ("6. Main experiment had 5 seeds (partly remediated: 20 and 8 in follow-ups); "
         "no multiplicity correction on secondary contrasts", 0, True),
    ], Inches(0.5), Inches(1.3), Inches(12.3), Inches(5.1), size=16)
    add_disclaimer(s)

    # ---- 13. Limitations ----
    s = blank(prs)
    add_title_bar(s, "Limitations — What This Is NOT", "Scope of every claim we make")
    add_image_fit(s, PLOTS / "fig2_noise_robustness.png",
                  Inches(6.9), Inches(1.2), Inches(6.0), Inches(3.0))
    add_bullets(s, [
        ("NOT a brain simulation. NOT biological validation. NOT EEG research.",
         0, True),
        ("Synthetic data only (see disclaimer) — no real recordings, no clinical "
         "relevance claimed", 0, False),
        ("Within-config numbers are optimistic (encoder shortcut); the honest "
         "generalization result is the chance-level B · held-out column", 0, False),
        ("Noise test insensitive (figure, right): flat lines ≠ robustness", 0, True),
        ("Statistical caveats: trial-level CIs approximate; main experiment 5 seeds; "
         "secondary contrasts not multiplicity-corrected", 0, False),
        ("Not run: real EEG, S2 task, Brian2 cross-checks, compute-matched curves",
         0, False),
    ], Inches(0.5), Inches(1.25), Inches(6.2), Inches(5.3), size=15)
    note(s, "Flat noise curves = weak manipulation, NOT evidence of robustness.")
    add_disclaimer(s)

    # ---- 14. Conclusion & future work ----
    s = blank(prs)
    add_title_bar(s, "Conclusion & Future Work", "What we proved, and what comes next")
    add_bullets(s, [
        ("Proved (with controls, CIs, and preregistration):", 0, True),
        ("reward-modulated learning genuinely learns in a spiking network — "
         "beats chance and every control, at every label budget", 1, False),
        ("…but supervised training beats it decisively on identical data, "
         "including the 10-label regime: no advantage demonstrated", 1, False),
        ("the encoder shortcut explains the over-optimistic within-config scores; "
         "a 20-seed replication explains the anomalous control", 1, False),
        ("Next steps:", 0, True),
        ("real-EEG benchmark under a frozen protocol (the honest path to biological "
         "relevance)", 1, False),
        ("redesign the encoder to remove identity-keying, re-run everything", 1, False),
        ("compute-matched reward-vs-supervised curves; ≥20 seeds on main cells",
         1, False),
        ("Reproduce everything: 3 scripts, 39 unit tests, SHA-256 manifests "
         "(see SUBMISSION_README.md)", 0, True),
    ], Inches(0.5), Inches(1.25), Inches(12.3), Inches(5.2), size=16)
    add_disclaimer(s)

    assert len(prs.slides) == 14, f"expected 14 slides, got {len(prs.slides)}"
    prs.save(str(OUT))
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"Wrote {path} (14 slides)")
