#!/usr/bin/env python3
"""Feedback-limited reward vs supervised learning experiment.

Preregistered protocol: FEEDBACK_LIMITED_RESULTS.md (written before execution).

Question: with very few labeled examples (10/20/30/50/100), can reward-modulated
learning stay competitive with supervised softmax trained on EXACTLY the same
examples?

- Data generation / splits / features / metrics imported from
  scripts/run_hackathon_comparison.py (original, unmodified).
- Original experiment outputs are never touched; outputs go to
  artifacts/hackathon/feedback_limited/.
- Feedback events and computational exposures reported SEPARATELY.
- All reward variants evaluated GREEDILY (no test-time exploration) per protocol.
- All reward variants are script-side subclasses; existing model files untouched.

ALL DATA ARE SYNTHETIC (spiking simulator). NO REAL EEG WAS USED OR VALIDATED.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/run_feedback_limited.py
  PYTHONPATH=. .venv/bin/python scripts/run_feedback_limited.py --quick
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_hackathon_comparison as hcx  # noqa: E402  (original, unmodified)

NOTICE = "SYNTHETIC SIMULATION ONLY - NO REAL EEG"
SEEDS = [11 * i for i in range(1, 9)]  # 11..88, includes all 5 original seeds
BUDGETS = [10, 20, 30, 50, 100]        # TOTAL labeled examples (1/2/3/5/10 per class)
ENCODINGS = hcx.ENCODINGS              # A_fixed_global, B_topology_randomized
CONDITIONS = ["within", "heldout"]
METHODS = ["random", "softmax", "reward_pure", "reward_full",
           "reward_shuffled", "reward_zero"]
PRIMARY = ["random", "softmax", "reward_pure"]
CHANCE = 0.10
SOFTMAX_EPOCHS = 500                   # full-batch passes over the budget subset
REWARD_PASSES = 1


# ---------------------------------------------------------------------------
# Nested stratified budget subsets (shared byte-identically by all methods)
# ---------------------------------------------------------------------------

def budget_subset(train_y: List[str], budget: int, encoding: str, seed: int,
                  labels: List[str]) -> List[int]:
    """Nested, stratified, seeded subset of train indices for a total budget."""
    per_class = budget // len(labels)
    if per_class * len(labels) != budget:
        raise ValueError(f"budget {budget} not divisible by {len(labels)} classes")
    rng = np.random.default_rng(hcx.stable_seed("subset", encoding, seed))
    idx_by_class: Dict[str, List[int]] = {}
    for i, y in enumerate(train_y):
        idx_by_class.setdefault(y, []).append(i)
    chosen: List[int] = []
    for c in sorted(labels):  # fixed order; rng consumed deterministically
        perm = rng.permutation(idx_by_class[c])
        chosen.extend(int(i) for i in perm[:per_class])
    chosen.sort()  # present subset in dataset order (dataset order is already shuffled)
    return chosen


def subset_hash(train_ids: List[str], idxs: List[int]) -> str:
    return hashlib.sha256("|".join(train_ids[i] for i in idxs).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Reward training (same logic as original; curve recorded per event)
# ---------------------------------------------------------------------------

def train_reward_pass(dec: Any, obs: List[Dict[str, Any]], y: List[str],
                      ) -> Dict[str, Any]:
    """One online predict->feedback pass. Identical to hcx.train_reward with
    curve_every=1 (small budgets need per-event curves)."""
    return hcx.train_reward(dec, obs, y, passes=REWARD_PASSES, curve_every=1)


def make_reward(kind: str, seed: int, labels: List[str],
                queue: Optional[List[float]] = None) -> Any:
    common = dict(labels=labels, lr=0.01, seed=seed,
                  feature_mode=hcx.FEATURE_MODE, feature_set=hcx.FEATURE_SET)
    if kind == "reward_pure":
        return hcx.RewardVariant(hint_scale=0.0, **common)
    if kind == "reward_full":
        return hcx.RewardVariant(hint_scale=0.2, **common)
    if kind == "reward_shuffled":
        return hcx.RewardVariant(hint_scale=0.0, reward_queue=queue, **common)
    if kind == "reward_zero":
        return hcx.RewardVariant(hint_scale=0.0, reward_override="zero", **common)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# One (seed, encoding) cell: all budgets x methods x conditions
# ---------------------------------------------------------------------------

def run_cell(seed: int, encoding: str, budgets: List[int], n_train: int, n_val: int,
             n_test: int, n_boot: int) -> Dict[str, Any]:
    cfg = hcx.make_base_config(seed, encoding)
    ds = hcx.generate_datasets(seed, encoding, cfg, n_train, n_val, n_test, [1.0])
    train_obs, train_y, train_ids = ds["train"]
    split_hashes = dict(ds["integrity"])

    rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    curve_rows: List[Dict[str, Any]] = []
    accounting_rows: List[Dict[str, Any]] = []

    for budget in budgets:
        idxs = budget_subset(train_y, budget, encoding, seed, hcx.STIMULI)
        sub_obs = [train_obs[i] for i in idxs]
        sub_y = [train_y[i] for i in idxs]
        shash = subset_hash(train_ids, idxs)
        # sanity: stratified
        from collections import Counter
        cnt = Counter(sub_y)
        assert set(cnt.values()) == {budget // len(hcx.STIMULI)}, cnt

        # ---- train methods on the identical subset ----
        fitted: Dict[str, Any] = {}

        rnd = hcx.RandomDecoder(labels=hcx.STIMULI, seed=seed)
        rnd.fit(sub_obs, sub_y)
        fitted["random"] = rnd

        sm = hcx.SoftmaxDecoder(lr=0.05, epochs=SOFTMAX_EPOCHS, l2=0.01, seed=seed,
                                feature_mode=hcx.FEATURE_MODE, feature_set=hcx.FEATURE_SET)
        sm.fit(sub_obs, sub_y)
        fitted["softmax"] = sm

        # reward_pure first: its reward sequence is yoked by reward_shuffled
        reward_infos: Dict[str, Dict[str, Any]] = {}
        rp = make_reward("reward_pure", seed, hcx.STIMULI)
        reward_infos["reward_pure"] = train_reward_pass(rp, sub_obs, sub_y)
        rp.enable_greedy_eval()
        fitted["reward_pure"] = rp

        rf = make_reward("reward_full", seed, hcx.STIMULI)
        reward_infos["reward_full"] = train_reward_pass(rf, sub_obs, sub_y)
        rf.enable_greedy_eval()
        fitted["reward_full"] = rf

        yoked = np.array(reward_infos["reward_pure"]["rewards_pass1"], dtype=np.float64)
        rng_perm = np.random.default_rng(hcx.stable_seed("flperm", encoding, seed, budget))
        permuted = [float(v) for v in yoked[rng_perm.permutation(len(yoked))]]
        rs = make_reward("reward_shuffled", seed, hcx.STIMULI, queue=permuted)
        reward_infos["reward_shuffled"] = train_reward_pass(rs, sub_obs, sub_y)
        rs.enable_greedy_eval()
        fitted["reward_shuffled"] = rs

        rz = make_reward("reward_zero", seed, hcx.STIMULI)
        reward_infos["reward_zero"] = train_reward_pass(rz, sub_obs, sub_y)
        rz.enable_greedy_eval()
        fitted["reward_zero"] = rz

        # ---- budget accounting (feedback vs compute, reported separately) ----
        for meth in METHODS:
            if meth == "random":
                fb, passes, exposures = 0, 0, 0
            elif meth == "softmax":
                fb, passes, exposures = budget, SOFTMAX_EPOCHS, budget * SOFTMAX_EPOCHS
            else:
                fb, passes, exposures = budget, REWARD_PASSES, budget * REWARD_PASSES
            accounting_rows.append({
                "encoding": encoding, "seed": seed, "budget": budget, "method": meth,
                "feedback_events": fb, "gradient_passes_or_epochs": passes,
                "example_exposures": exposures,
                "note": ("labels available simultaneously in one full-batch fit"
                         if meth == "softmax" else
                         "one predict->feedback event per labeled example"
                         if meth.startswith("reward") else "no labels used"),
            })

        # ---- evaluate on identical test sets ----
        for cond in CONDITIONS:
            te_obs, te_y, _ = ds[cond]
            for mi, meth in enumerate(METHODS):
                dec = fitted[meth]
                preds = [dec.predict(o).predicted_label for o in te_obs]
                m = hcx.evaluate_predictions(te_y, preds, hcx.STIMULI, n_boot=n_boot,
                                             seed=hcx.stable_seed("flboot", encoding, seed,
                                                                  budget, cond, mi))
                row: Dict[str, Any] = {
                    "encoding": encoding, "seed": seed, "budget": budget,
                    "condition": cond, "method": meth,
                    "n_train_pool": len(train_y), "n_feedback": len(sub_y),
                    "n_test": m.pop("n"),
                    "subset_hash": shash,
                    "train_hash": split_hashes["train"],
                    "test_hash": split_hashes[cond],
                    "reward_eval": "greedy" if meth.startswith("reward") else "deterministic",
                    "notice": NOTICE,
                }
                row.update(m)
                rows.append(row)

                # per-class precision/recall
                label_idx = {l: i for i, l in enumerate(hcx.STIMULI)}
                k = len(hcx.STIMULI)
                cm = np.zeros((k, k), dtype=np.int64)
                for yt, yp in zip(te_y, preds):
                    cm[label_idx[yt], label_idx[yp]] += 1
                support = cm.sum(axis=1)
                psum = cm.sum(axis=0)
                diag = np.diag(cm).astype(float)
                for ci, c in enumerate(hcx.STIMULI):
                    per_class_rows.append({
                        "encoding": encoding, "seed": seed, "budget": budget,
                        "condition": cond, "method": meth, "class": c,
                        "precision": float(diag[ci] / psum[ci]) if psum[ci] else 0.0,
                        "recall": float(diag[ci] / support[ci]) if support[ci] else 0.0,
                        "support": int(support[ci]),
                    })
        # curves (from stored infos)
        for meth, info in reward_infos.items():
            for (evt, acc) in info["curve"]:
                curve_rows.append({"encoding": encoding, "seed": seed, "budget": budget,
                                   "method": meth, "event": int(evt),
                                   "online_train_acc": float(acc)})

    return {"rows": rows, "per_class": per_class_rows, "curves": curve_rows,
            "accounting": accounting_rows}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "hackathon" / "feedback_limited"))
    ap.add_argument("--quick", action="store_true", help="smoke test (2 seeds; not for reporting)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    seeds = SEEDS[:2] if args.quick else SEEDS
    budgets = [10, 50] if args.quick else BUDGETS
    n_train, n_val, n_test = (10, 5, 10) if args.quick else (30, 10, 20)
    n_boot = 200 if args.quick else args.n_boot

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    config: Dict[str, Any] = {
        "protocol": "FEEDBACK_LIMITED_RESULTS.md (preregistered)",
        "quick": args.quick, "seeds": seeds, "budgets": budgets,
        "encodings": ENCODINGS, "conditions": CONDITIONS, "methods": METHODS,
        "primary_methods": PRIMARY,
        "n_train_pool_per_class": n_train, "n_val_per_class": n_val,
        "n_test_per_class": n_test, "n_boot": n_boot,
        "softmax": {"lr": 0.05, "epochs": SOFTMAX_EPOCHS, "l2": 0.01},
        "reward": {"lr": 0.01, "passes": REWARD_PASSES, "hint_pure": 0.0,
                   "hint_full": 0.2, "eval": "greedy (no test-time exploration)"},
        "subset_rule": "nested stratified 1/2/3/5/10 per class; "
                       "default_rng(stable_seed('subset', encoding, seed))",
        "chance": CHANCE, "notice": NOTICE,
        "python": platform.python_version(), "numpy": np.__version__,
        "started_at_unix": time.time(),
    }

    t0 = time.time()
    all_rows: List[Dict[str, Any]] = []
    all_per_class: List[Dict[str, Any]] = []
    all_curves: List[Dict[str, Any]] = []
    all_accounting: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []

    for encoding in ENCODINGS:
        for seed in seeds:
            print(f"=== {encoding} | seed {seed} ===", flush=True)
            try:
                res = run_cell(seed, encoding, budgets, n_train, n_val, n_test, n_boot)
            except Exception as e:  # pragma: no cover
                failures.append({"cell": f"{encoding}/{seed}", "error": repr(e),
                                 "tb": traceback.format_exc()})
                print(f"  FAILED: {e!r}", flush=True)
                continue
            all_rows.extend(res["rows"])
            all_per_class.extend(res["per_class"])
            all_curves.extend(res["curves"])
            all_accounting.extend(res["accounting"])
            print(f"  done ({len(all_rows)} rows)", flush=True)

    config["elapsed_seconds"] = time.time() - t0
    config["failures"] = failures
    config["n_result_rows"] = len(all_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    files = {
        "long": outdir / "feedback_long.csv",
        "per_class": outdir / "feedback_per_class.csv",
        "curves": outdir / "feedback_learning_curves.csv",
        "accounting": outdir / "budget_accounting.csv",
        "config": outdir / "feedback_config.json",
    }
    write_csv(files["long"], all_rows)
    write_csv(files["per_class"], all_per_class)
    write_csv(files["curves"], all_curves)
    write_csv(files["accounting"], all_accounting)
    files["config"].write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    if not all_rows:
        print("NO RESULTS", file=sys.stderr)
        return 2

    # ---- aggregation ----
    import pandas as pd
    df = pd.DataFrame(all_rows)

    summary_rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(["encoding", "condition", "budget", "method"]):
        row: Dict[str, Any] = dict(zip(["encoding", "condition", "budget", "method"], keys))
        row["n_seeds"] = int(g["seed"].nunique())
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            v = g[metric].values.astype(float)
            n = len(v)
            row[f"{metric}_mean"] = float(v.mean())
            row[f"{metric}_sd"] = float(v.std(ddof=1)) if n > 1 else 0.0
            row[f"{metric}_min"] = float(v.min())
            row[f"{metric}_max"] = float(v.max())
            from math import sqrt
            if n > 1:
                try:
                    from scipy import stats as _st
                    tcrit = float(_st.t.ppf(0.975, n - 1))
                except Exception:
                    tcrit = 1.96
                se = float(v.std(ddof=1)) / sqrt(n)
                row[f"{metric}_mean_ci_low"] = float(v.mean() - tcrit * se)
                row[f"{metric}_mean_ci_high"] = float(v.mean() + tcrit * se)
            rng = np.random.default_rng(hcx.stable_seed("flsummary", keys, metric))
            boots = np.array([v[rng.integers(0, n, n)].mean() for _ in range(10000)])
            row[f"{metric}_boot_ci_low"] = float(np.quantile(boots, 0.025))
            row[f"{metric}_boot_ci_high"] = float(np.quantile(boots, 0.975))
        row["chance"] = CHANCE
        summary_rows.append(row)

    # preregistered paired contrasts: reward_pure - softmax (+ secondary)
    contrast_defs = [("reward_pure", "softmax"), ("reward_full", "softmax"),
                     ("reward_pure", "random"), ("reward_full", "reward_pure"),
                     ("reward_shuffled", "reward_zero"), ("softmax", "random")]
    contrast_rows: List[Dict[str, Any]] = []
    for (enc, cond, budget) in [(e, c, b) for e in ENCODINGS for c in CONDITIONS
                                for b in budgets]:
        sub = df[(df.encoding == enc) & (df.condition == cond) & (df.budget == budget)]
        if sub.empty:
            continue
        for (a, b) in contrast_defs:
            sa = sub[sub.method == a].set_index("seed")
            sb = sub[sub.method == b].set_index("seed")
            common = sorted(set(sa.index) & set(sb.index))
            if not common:
                continue
            row = {"encoding": enc, "condition": cond, "budget": budget,
                   "method_a": a, "method_b": b, "contrast": f"{a} - {b}",
                   "n_seeds": len(common), "seeds": ",".join(str(s) for s in common)}
            for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                d = np.array([float(sa.loc[s, metric]) - float(sb.loc[s, metric])
                              for s in common])
                rng = np.random.default_rng(hcx.stable_seed("flcontrast", enc, cond,
                                                             budget, a, b, metric))
                boots = np.array([d[rng.integers(0, len(d), len(d))].mean()
                                  for _ in range(10000)])
                row[f"{metric}_diff_mean"] = float(d.mean())
                row[f"{metric}_diff_sd"] = float(d.std(ddof=1)) if len(d) > 1 else 0.0
                row[f"{metric}_diff_ci_low"] = float(np.quantile(boots, 0.025))
                row[f"{metric}_diff_ci_high"] = float(np.quantile(boots, 0.975))
                row[f"{metric}_n_positive"] = int(np.sum(d > 0))
            contrast_rows.append(row)

    write_csv(outdir / "feedback_summary.csv", summary_rows)
    write_csv(outdir / "feedback_paired_contrasts.csv", contrast_rows)

    # ---- validity checks ----
    def mean_for(meth: str, cond: str, enc: Optional[str] = None) -> float:
        g = df[(df.method == meth) & (df.condition == cond)]
        if enc:
            g = g[g.encoding == enc]
        return float(g["balanced_accuracy"].mean()) if len(g) else float("nan")

    validity = {
        "chance": CHANCE,
        "random_mean_bal_acc_all_cells": mean_for("random", "within"),
        "reward_shuffled_mean_bal_acc": mean_for("reward_shuffled", "within"),
        "reward_zero_mean_bal_acc": mean_for("reward_zero", "within"),
        "softmax_within_A_at100": float(df[(df.method == "softmax") &
                                           (df.encoding == "A_fixed_global") &
                                           (df.condition == "within") &
                                           (df.budget == 100)]["balanced_accuracy"].mean()),
    }

    # ---- plots ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 7.5, "figure.dpi": 120,
                         "savefig.dpi": 300, "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = {"random": "#888888", "softmax": "#1f77b4", "reward_pure": "#ff7f0e",
              "reward_full": "#d62728", "reward_shuffled": "#9467bd",
              "reward_zero": "#c7c7c7"}
    plots: List[str] = []

    def _save(fig, name: str) -> None:
        for ext in ("png", "pdf"):
            p = plotdir / f"{name}.{ext}"
            fig.savefig(p, bbox_inches="tight")
            plots.append(str(p))
        plt.close(fig)

    # FL1: learning curves across budgets (4 panels: enc x cond)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9), sharey=True)
    for ax, (enc, cond) in zip(axes, [(e, c) for e in ENCODINGS for c in CONDITIONS]):
        for meth in METHODS:
            g = df[(df.encoding == enc) & (df.condition == cond) & (df.method == meth)]
            if g.empty:
                continue
            grp = g.groupby("budget")["balanced_accuracy"]
            xs = np.array(sorted(grp.mean().index), dtype=float)
            means = np.array([float(grp.mean().loc[x]) for x in xs])
            sds = np.array([float(grp.std().loc[x]) if grp.count().loc[x] > 1 else 0.0
                            for x in xs])
            ls = "--" if meth in ("reward_shuffled", "reward_zero", "random") else "-"
            ax.plot(xs, means, ls + "o", color=colors[meth], ms=3, lw=1.3, label=meth)
            ax.fill_between(xs, means - sds, means + sds, color=colors[meth], alpha=0.10)
        ax.axhline(CHANCE, color="black", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_title(f"{enc.split('_')[0]} · {cond}", fontsize=8.5)
        ax.set_xlabel("Labeled feedback examples")
    axes[0].set_ylabel("Balanced accuracy")
    axes[-1].legend(loc="lower right", frameon=False, ncol=2)
    fig.suptitle("Feedback-limited learning: identical labeled examples for all methods "
                 "(mean ± SD across seeds; dotted = chance; synthetic data)",
                 fontsize=9, y=1.04)
    fig.tight_layout()
    _save(fig, "flfig1_budget_curves")

    # FL2: paired difference reward_pure - softmax with CI per budget (4 panels)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9), sharey=True)
    prim = [r for r in contrast_rows if r["contrast"] == "reward_pure - softmax"]
    for ax, (enc, cond) in zip(axes, [(e, c) for e in ENCODINGS for c in CONDITIONS]):
        sub = [r for r in prim if r["encoding"] == enc and r["condition"] == cond]
        sub.sort(key=lambda r: r["budget"])
        if not sub:
            continue
        xs = [r["budget"] for r in sub]
        ys = [r["balanced_accuracy_diff_mean"] for r in sub]
        lo = [r["balanced_accuracy_diff_ci_low"] for r in sub]
        hi = [r["balanced_accuracy_diff_ci_high"] for r in sub]
        ax.axhline(0, color="black", lw=0.9)
        ax.plot(xs, ys, "-o", color="#ff7f0e", ms=4, lw=1.4)
        ax.fill_between(xs, lo, hi, color="#ff7f0e", alpha=0.18)
        ax.set_xscale("log")
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_title(f"{enc.split('_')[0]} · {cond}", fontsize=8.5)
        ax.set_xlabel("Feedback budget")
    axes[0].set_ylabel("reward_pure − softmax\n(balanced accuracy, paired)")
    fig.suptitle("Preregistered contrast across budgets (points = seed-paired mean, "
                 "band = 95% seed-bootstrap CI; above 0 favors reward)", fontsize=9, y=1.04)
    fig.tight_layout()
    _save(fig, "flfig2_paired_contrast")

    # FL3: budget accounting (feedback events vs example exposures)
    acc_df = pd.DataFrame(all_accounting)
    agg = acc_df.groupby(["budget", "method"])["example_exposures"].mean().unstack()
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    x = np.arange(len(agg.index))
    w = 0.38
    ax.bar(x - w / 2, agg["softmax"], w, color="#1f77b4", label="softmax (500 epochs)")
    ax.bar(x + w / 2, agg["reward_pure"], w, color="#ff7f0e", label="reward (1 pass)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in agg.index])
    ax.set_xlabel("Feedback budget (labeled examples)")
    ax.set_ylabel("Example-exposures (log scale)")
    ax.legend(frameon=False)
    ax.set_title("Equal feedback ≠ equal compute (reported separately)")
    fig.tight_layout()
    _save(fig, "flfig3_budget_accounting")

    manifest = {"notice": NOTICE, "generated_at_unix": time.time(), "files": {},
                "plots": plots, "n_failures": len(failures), "validity": validity}
    for name, p in files.items():
        if p.exists():
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            manifest["files"][name] = {"path": rel, "sha256": sha256_file(p)}
    for extra in ("feedback_summary.csv", "feedback_paired_contrasts.csv"):
        p = outdir / extra
        if p.exists():
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            manifest["files"][extra] = {"path": rel, "sha256": sha256_file(p)}
    (outdir / "feedback_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    print("\n=== VALIDITY ===", flush=True)
    for k, v in validity.items():
        print(f"  {k}: {v}", flush=True)
    print("\n=== PRIMARY CONTRAST reward_pure - softmax (balanced accuracy) ===", flush=True)
    for r in sorted(prim, key=lambda r: (r["encoding"], r["condition"], r["budget"])):
        print(f"  {r['encoding'][:1]} / {r['condition']:8s} / b={r['budget']:3d}: "
              f"{r['balanced_accuracy_diff_mean']:+.3f} "
              f"[{r['balanced_accuracy_diff_ci_low']:+.3f}, "
              f"{r['balanced_accuracy_diff_ci_high']:+.3f}] "
              f"pos={r['balanced_accuracy_n_positive']}/{r['n_seeds']}", flush=True)
    if failures:
        print(f"\n!! {len(failures)} failures recorded", flush=True)
    print(f"\nWrote outputs to {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
