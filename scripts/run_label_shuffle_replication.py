#!/usr/bin/env python3
"""Label-shuffle anomaly replication (>=20 seeds) + mechanism analysis.

Preregistered protocol: LABEL_SHUFFLE_ANALYSIS.md (written before execution).

Preserves the original experiment exactly by IMPORTING scripts/run_hackathon_
comparison.py (data generation, split logic, label shuffling, models, metrics).
Original artifacts under artifacts/hackathon/ are never touched; outputs go to
artifacts/hackathon/label_shuffle_replication/.

ALL DATA ARE SYNTHETIC (spiking simulator). NO REAL EEG WAS USED OR VALIDATED.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/run_label_shuffle_replication.py
  PYTHONPATH=. .venv/bin/python scripts/run_label_shuffle_replication.py --quick
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_hackathon_comparison as hcx  # noqa: E402  (original, unmodified)

NOTICE = "SYNTHETIC SIMULATION ONLY - NO REAL EEG"
SEEDS = [11 * i for i in range(1, 21)]  # 11..220, includes the original 5
ENCODINGS = hcx.ENCODINGS
CONDITIONS = ["within", "heldout"]
METHODS = ["random", "softmax", "softmax_labelshuffle"]
CHANCE = 0.10


# ---------------------------------------------------------------------------
# Mechanism probes
# ---------------------------------------------------------------------------

def cluster_purity(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    """Probe A: per-true-class concentration of predictions (H1 purity)."""
    shares = []
    fixed = []
    mapping = {}
    for c in labels:
        idx = [i for i, y in enumerate(y_true) if y == c]
        if not idx:
            continue
        preds = [y_pred[i] for i in idx]
        counts: Dict[str, int] = {}
        for p in preds:
            counts[p] = counts.get(p, 0) + 1
        best = max(counts, key=counts.get)
        shares.append(counts[best] / len(preds))
        mapping[c] = best
        if best == c:
            fixed.append(c)
    purity = float(np.mean(shares)) if shares else float("nan")
    return {
        "purity": purity,
        "n_fixed_points": len(fixed),
        "fixed_classes": "|".join(fixed),
        "cluster_to_label": json.dumps(mapping, sort_keys=True),
    }


def monte_carlo_null(purity: float, n_classes: int = 10, n_sim: int = 100_000,
                     seed: int = 0) -> Dict[str, float]:
    """Probe B: accuracy distribution under H1 with the EMPIRICAL purity.

    Model (corrected - see reanalysis note): each test point of true class c is
    correct with probability  P = purity * 1[f(c)=c] + (1-purity)/n_classes,
    where f is a uniformly random function c -> predicted-label. Test set
    balanced (n_per_class per class). This model is unbiased at chance:
    E[accuracy] = 0.10 for any purity.
    """
    rng = np.random.default_rng(seed)
    f = rng.integers(0, n_classes, size=(n_sim, n_classes))
    fixed = (f == np.arange(n_classes))
    n_per_class = 200 // n_classes
    p_correct = np.where(fixed,
                         purity + (1.0 - purity) / n_classes,
                         (1.0 - purity) / n_classes)
    correct = rng.binomial(n_per_class, p_correct)  # (n_sim, n_classes)
    acc = correct.sum(axis=1) / (n_per_class * n_classes)
    return {
        "null_mean": float(np.mean(acc)),
        "null_sd": float(np.std(acc, ddof=1)),
        "null_p025": float(np.quantile(acc, 0.025)),
        "null_p975": float(np.quantile(acc, 0.975)),
        "null_p99": float(np.quantile(acc, 0.99)),
    }


def h1_predicted_accuracy(purity: float, n_fixed: int, n_classes: int = 10) -> float:
    """Closed-form H1 expectation for a seed given its purity and fixed-point count."""
    return purity * (n_fixed / n_classes) + (1.0 - purity) / n_classes


def shuffle_sanity(train_y: List[str], shuffled_y: List[str], labels: List[str]) -> Dict[str, Any]:
    """Probe H2: verify the shuffle is a correct, complete permutation."""
    from collections import Counter
    agree = sum(1 for a, b in zip(train_y, shuffled_y) if a == b)
    return {
        "train_shuffle_agreement": agree / len(train_y),
        "multiset_equal": Counter(train_y) == Counter(shuffled_y),
        "n_unique_shuffled": len(set(shuffled_y)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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


def run_cell(seed: int, encoding: str, n_train: int, n_test: int, n_boot: int,
             record_confusion: bool = True) -> Dict[str, Any]:
    """Generate one (seed, encoding) dataset and evaluate the 3 methods."""
    cfg = hcx.make_base_config(seed, encoding)
    ds = hcx.generate_datasets(seed, encoding, cfg, n_train, 10, n_test, [1.0])
    train_obs, train_y, _ = ds["train"]

    # shuffle exactly like the original script
    rng_shuf = np.random.default_rng(seed + 999)
    shuffled_y = list(train_y)
    rng_shuf.shuffle(shuffled_y)
    sanity = shuffle_sanity(train_y, shuffled_y, hcx.STIMULI)

    decoders: Dict[str, Any] = {}
    rnd = hcx.RandomDecoder(labels=hcx.STIMULI, seed=seed)
    rnd.fit(train_obs, train_y)
    decoders["random"] = rnd

    sm = hcx.SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed,
                            feature_mode=hcx.FEATURE_MODE, feature_set=hcx.FEATURE_SET)
    sm.fit(train_obs, train_y)
    decoders["softmax"] = sm

    sm_shuf = hcx.SoftmaxDecoder(lr=0.05, epochs=500, l2=0.01, seed=seed,
                                 feature_mode=hcx.FEATURE_MODE, feature_set=hcx.FEATURE_SET)
    sm_shuf.fit(train_obs, shuffled_y)
    decoders["softmax_labelshuffle"] = sm_shuf

    rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    cluster_rows: List[Dict[str, Any]] = []
    split_hashes = dict(ds["integrity"])

    for cond in CONDITIONS:
        te_obs, te_y, _ = ds[cond]
        for mi, meth in enumerate(METHODS):
            preds = [decoders[meth].predict(o).predicted_label for o in te_obs]
            m = hcx.evaluate_predictions(te_y, preds, hcx.STIMULI, n_boot=n_boot,
                                         seed=hcx.stable_seed("repboot", encoding, seed, cond, mi))
            row = {
                "encoding": encoding, "seed": seed, "condition": cond, "method": meth,
                "n_train": len(train_y), "n_test": m.pop("n"),
                "train_hash": split_hashes["train"], "test_hash": split_hashes[cond],
                "train_shuffle_agreement": sanity["train_shuffle_agreement"],
                "shuffle_multiset_equal": sanity["multiset_equal"],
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
            pred_sum = cm.sum(axis=0)
            diag = np.diag(cm).astype(float)
            for ci, c in enumerate(hcx.STIMULI):
                prec = float(diag[ci] / pred_sum[ci]) if pred_sum[ci] else 0.0
                rec = float(diag[ci] / support[ci]) if support[ci] else 0.0
                per_class_rows.append({
                    "encoding": encoding, "seed": seed, "condition": cond,
                    "method": meth, "class": c, "precision": prec, "recall": rec,
                    "support": int(support[ci]),
                })

            if meth == "softmax_labelshuffle" and record_confusion:
                cluster_rows.append({
                    "encoding": encoding, "seed": seed, "condition": cond,
                    **cluster_purity(te_y, preds, hcx.STIMULI),
                    "balanced_accuracy": m["balanced_accuracy"],
                })
    return {"rows": rows, "per_class": per_class_rows, "cluster": cluster_rows,
            "sanity": sanity}


def determinism_check(n_boot: int) -> Dict[str, Any]:
    """Run seed 11 / encoding A twice from scratch; predictions must match."""
    r1 = run_cell(11, "A_fixed_global", 30, 10, n_boot=50, record_confusion=False)
    r2 = run_cell(11, "A_fixed_global", 30, 10, n_boot=50, record_confusion=False)
    same = True
    for a, b in zip(r1["rows"], r2["rows"]):
        for key in ("accuracy", "balanced_accuracy", "macro_f1"):
            if a[key] != b[key]:
                same = False
    return {"deterministic": same,
            "detail": "seed 11 / A regenerated+retrained twice; metrics identical" if same
            else "MISMATCH between repeated runs"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(ROOT / "artifacts" / "hackathon" / "label_shuffle_replication"))
    ap.add_argument("--quick", action="store_true", help="smoke test (3 seeds; not for reporting)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--reanalyze", action="store_true",
                    help="recompute null/mechanism/fig2 from saved CSVs "
                         "(raw run outputs are NOT rewritten)")
    args = ap.parse_args()

    seeds = SEEDS[:3] if args.quick else SEEDS
    n_train, n_test = (10, 10) if args.quick else (30, 20)
    n_boot = 200 if args.quick else args.n_boot

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir = outdir / "plots"
    plotdir.mkdir(parents=True, exist_ok=True)

    import pandas as pd

    if args.reanalyze:
        # ---- load saved raw outputs (never rewritten) ----
        df = pd.read_csv(outdir / "replication_results_long.csv")
        all_cluster = pd.read_csv(outdir / "cluster_mapping_analysis.csv").to_dict("records")
        config = json.loads((outdir / "replication_config.json").read_text(encoding="utf-8"))
        det = config.get("determinism_check", {"deterministic": None})
        all_rows = df.to_dict("records")
        all_per_class: List[Dict[str, Any]] = []
        sanity_all: List[Dict[str, Any]] = []
        failures = config.get("failures", [])
        print(f"reanalyze: loaded {len(all_rows)} rows, {len(all_cluster)} cluster records",
              flush=True)
    else:
        config: Dict[str, Any] = {
            "protocol": "LABEL_SHUFFLE_ANALYSIS.md (preregistered)",
            "quick": args.quick, "seeds": seeds, "n_seeds": len(seeds),
            "encodings": ENCODINGS, "conditions": CONDITIONS, "methods": METHODS,
            "n_train_per_class": n_train, "n_test_per_class": n_test, "n_boot": n_boot,
            "chance": CHANCE, "notice": NOTICE,
            "preserved_from_original": [
                "generate_datasets / make_base_config / make_held_out_config",
                "label shuffle: default_rng(seed+999) over list(train_y)",
                "SoftmaxDecoder lr=0.05 epochs=500 l2=0.01 seed=seed",
                "feature_mode=combined feature_set=neuron_index",
                "evaluate_predictions (accuracy, balanced_accuracy, macro_f1 + bootstrap CI)",
            ],
            "python": platform.python_version(), "numpy": np.__version__,
            "started_at_unix": time.time(),
        }

        t0 = time.time()
        all_rows = []
        all_per_class = []
        all_cluster = []
        failures = []
        sanity_all = []

        for encoding in ENCODINGS:
            for seed in seeds:
                print(f"=== {encoding} | seed {seed} ===", flush=True)
                try:
                    res = run_cell(seed, encoding, n_train, n_test, n_boot)
                except Exception as e:  # pragma: no cover
                    import traceback
                    failures.append({"cell": f"{encoding}/{seed}", "error": repr(e),
                                     "tb": traceback.format_exc()})
                    print(f"  FAILED: {e!r}", flush=True)
                    continue
                all_rows.extend(res["rows"])
                all_per_class.extend(res["per_class"])
                all_cluster.extend(res["cluster"])
                sanity_all.append({"encoding": encoding, "seed": seed, **res["sanity"]})
                print(f"  done ({len(all_rows)} rows)", flush=True)

        # determinism probe (protocol §1.3)
        print("=== determinism check (seed 11 / A, run twice) ===", flush=True)
        det = determinism_check(n_boot)
        print(f"  deterministic: {det['deterministic']}", flush=True)
        config["elapsed_seconds"] = time.time() - t0
        config["failures"] = failures
        config["determinism_check"] = det

    # Monte-Carlo nulls from empirical purity (per cell)
    null_rows: List[Dict[str, Any]] = []
    for cl in all_cluster:
        null = monte_carlo_null(cl["purity"], seed=hcx.stable_seed("null", cl["encoding"],
                                                                   cl["seed"], cl["condition"]))
        null_rows.append({**{k: cl[k] for k in ("encoding", "seed", "condition")},
                          **null,
                          "observed_accuracy": cl["balanced_accuracy"],
                          "purity": cl["purity"],
                          "n_fixed_points": cl["n_fixed_points"]})

    # ---- summary statistics (seed-level) ----
    df = pd.DataFrame(all_rows)
    summary_rows: List[Dict[str, Any]] = []
    for keys, g in df.groupby(["encoding", "condition", "method"]):
        row: Dict[str, Any] = dict(zip(["encoding", "condition", "method"], keys))
        row["n_seeds"] = int(g["seed"].nunique())
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            v = g[metric].values.astype(float)
            row[f"{metric}_mean"] = float(v.mean())
            row[f"{metric}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            row[f"{metric}_min"] = float(v.min())
            row[f"{metric}_max"] = float(v.max())
            # t-based 95% CI of the mean (seed-level; seeds are the unit)
            from math import sqrt
            from statistics import NormalDist
            n = len(v)
            if n > 1:
                se = float(v.std(ddof=1)) / sqrt(n)
                # t critical approx for df>=19 ~ 2.093; use exact via scipy if present
                try:
                    from scipy import stats as _st
                    tcrit = float(_st.t.ppf(0.975, n - 1))
                except Exception:
                    tcrit = 2.093 if n == 20 else 1.96
                row[f"{metric}_mean_ci_low"] = float(v.mean() - tcrit * se)
                row[f"{metric}_mean_ci_high"] = float(v.mean() + tcrit * se)
            rng = np.random.default_rng(hcx.stable_seed("repmean", keys, metric))
            boots = np.array([v[rng.integers(0, n, n)].mean() for _ in range(10000)])
            row[f"{metric}_boot_ci_low"] = float(np.quantile(boots, 0.025))
            row[f"{metric}_boot_ci_high"] = float(np.quantile(boots, 0.975))
        row["chance"] = CHANCE
        summary_rows.append(row)

    # mechanism summary per cell (labelshuffle only)
    mech_rows: List[Dict[str, Any]] = []
    cl_df = pd.DataFrame(all_cluster)
    if len(cl_df):
        for keys, g in cl_df.groupby(["encoding", "condition"]):
            nulls = [r for r in null_rows
                     if r["encoding"] == keys[0] and r["condition"] == keys[1]]
            acc = g["balanced_accuracy"].values.astype(float)
            pur = g["purity"].values.astype(float)
            fx = g["n_fixed_points"].values.astype(float)
            from math import sqrt
            n = len(acc)
            try:
                from scipy import stats as _st
                tcrit = float(_st.t.ppf(0.975, n - 1))
                tstat, p_two = _st.ttest_1samp(acc, CHANCE)
            except Exception:
                tcrit, tstat, p_two = 2.093, float("nan"), float("nan")
            se = float(acc.std(ddof=1)) / sqrt(n) if n > 1 else float("nan")
            # Spearman: purity vs |acc - chance|
            try:
                rho, p_rho = _st.spearmanr(pur, np.abs(acc - CHANCE))
            except Exception:
                rho, p_rho = float("nan"), float("nan")
            # H1 closed-form prediction per seed: rho*K/10 + (1-rho)/10
            h1_pred = np.array([h1_predicted_accuracy(p, int(k))
                                for p, k in zip(pur, fx)])
            try:
                rho_h1, p_rho_h1 = _st.spearmanr(h1_pred, acc)
            except Exception:
                rho_h1, p_rho_h1 = float("nan"), float("nan")
            mech_rows.append({
                "encoding": keys[0], "condition": keys[1], "n_seeds": n,
                "acc_mean": float(acc.mean()), "acc_sd": float(acc.std(ddof=1)),
                "acc_ci_low": float(acc.mean() - tcrit * se),
                "acc_ci_high": float(acc.mean() + tcrit * se),
                "t_vs_chance": float(tstat), "p_two_sided": float(p_two),
                "purity_mean": float(pur.mean()), "purity_sd": float(pur.std(ddof=1)),
                "fixed_points_mean": float(fx.mean()),
                "fixed_points_sd": float(fx.std(ddof=1)),
                "null_mean_of_means": float(np.mean([r["null_mean"] for r in nulls])),
                "null_sd_mean": float(np.mean([r["null_sd"] for r in nulls])),
                "h1_pred_mean": float(h1_pred.mean()),
                "h1_residual_mean": float(np.mean(acc - h1_pred)),
                "spearman_h1pred_vs_obs": float(rho_h1),
                "spearman_h1pred_p": float(p_rho_h1),
                "spearman_purity_vs_dev": float(rho),
                "spearman_p": float(p_rho),
                "n_seeds_outside_null95": int(sum(
                    1 for r in nulls
                    if r["observed_accuracy"] < r["null_p025"]
                    or r["observed_accuracy"] > r["null_p975"])),
            })

    # ---- write outputs ----
    files = {
        "long": outdir / "replication_results_long.csv",
        "summary": outdir / "replication_summary.csv",
        "per_class": outdir / "replication_per_class.csv",
        "cluster": outdir / "cluster_mapping_analysis.csv",
        "null": outdir / "monte_carlo_null.csv",
        "mechanism": outdir / "mechanism_summary.csv",
        "sanity": outdir / "shuffle_sanity.csv",
        "config": outdir / "replication_config.json",
    }
    if args.reanalyze:
        # raw run outputs (long/summary/per_class/cluster/sanity) are preserved
        # byte-for-byte; only derived null/mechanism/config are recomputed.
        write_csv(files["null"], null_rows)
        write_csv(files["mechanism"], mech_rows)
        config["reanalysis_note"] = (
            "Monte-Carlo null corrected: per-point P(correct) = purity*1[f(c)=c] + "
            "(1-purity)/10 (the initial implementation double-counted impure credit "
            "and was biased high to ~0.13). Raw run outputs unchanged."
        )
        config["reanalyzed_at_unix"] = time.time()
        files["config"].write_text(json.dumps(config, indent=2, default=str),
                                   encoding="utf-8")
    else:
        write_csv(files["long"], all_rows)
        write_csv(files["summary"], summary_rows)
        write_csv(files["per_class"], all_per_class)
        write_csv(files["cluster"], all_cluster)
        write_csv(files["null"], null_rows)
        write_csv(files["mechanism"], mech_rows)
        write_csv(files["sanity"], sanity_all)
        files["config"].write_text(json.dumps(config, indent=2, default=str),
                                   encoding="utf-8")

    # ---- plots ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "figure.dpi": 120, "savefig.dpi": 300,
                         "axes.spines.top": False, "axes.spines.right": False})
    plots: List[str] = []
    colors = {"random": "#888888", "softmax": "#1f77b4",
              "softmax_labelshuffle": "#d62728"}

    # fig R1: per-cell strip/hist of labelshuffle accuracy across 20 seeds
    # (full-run mode only; reanalyze preserves the executed run's figure bytes)
    if not args.reanalyze:
        fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.8), sharey=True)
        for ax, (enc, cond) in zip(axes, [(e, c) for e in ENCODINGS for c in CONDITIONS]):
            for meth in METHODS:
                g = df[(df.encoding == enc) & (df.condition == cond) & (df.method == meth)]
                if g.empty:
                    continue
                vals = g["balanced_accuracy"].values.astype(float)
                xi = ["random", "softmax", "labelshuffle"].index(
                    {"random": "random", "softmax": "softmax",
                     "softmax_labelshuffle": "labelshuffle"}[meth])
                ax.plot(np.full(len(vals), xi) + np.linspace(-0.12, 0.12, len(vals)),
                        vals, "o", color=colors[meth], alpha=0.55, ms=4)
                ax.errorbar(xi, vals.mean(),
                            yerr=vals.std(ddof=1) if len(vals) > 1 else 0,
                            fmt="D", color=colors[meth], ms=5, capsize=3, lw=1.4)
            ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
            ax.set_xticks(range(3))
            ax.set_xticklabels(["rand", "softmax", "shuf"], rotation=15)
            ax.set_title(f"{enc.split('_')[0]} · {cond}", fontsize=8.5)
        axes[0].set_ylabel("Balanced accuracy")
        fig.suptitle("Label-shuffle replication: 20 seeds per cell (dots=seeds, diamond=mean±SD, dashed=chance)",
                     fontsize=9, y=1.03)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = plotdir / f"repl_fig1_distributions.{ext}"
            fig.savefig(p, bbox_inches="tight")
            plots.append(str(p))
        plt.close(fig)

    # fig R2: mechanism — purity vs accuracy, empirical vs Monte-Carlo null
    if len(cl_df):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1))
        ax = axes[0]
        for enc, mk in (("A_fixed_global", "o"), ("B_topology_randomized", "s")):
            g = cl_df[cl_df.encoding == enc]
            ax.scatter(g["purity"], g["balanced_accuracy"], marker=mk, s=34,
                       alpha=0.7, label=enc)
        ax.axhline(CHANCE, color="black", ls="--", lw=0.8)
        ax.set_xlabel("Cluster→label purity of shuffled model (probe A)")
        ax.set_ylabel("Balanced accuracy")
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("H1: predictions concentrate per true class", fontsize=9)

        ax = axes[1]
        for enc, col in (("A_fixed_global", "#1f77b4"), ("B_topology_randomized", "#d62728")):
            nr = [r for r in null_rows if r["encoding"] == enc]
            obs = np.array([r["observed_accuracy"] for r in nr])
            nm = np.array([r["null_mean"] for r in nr])
            nsd = np.array([r["null_sd"] for r in nr])
            ax.errorbar(nm, obs, yerr=1.96 * nsd, fmt="o", color=col, alpha=0.55,
                        ms=4, lw=0.8, label=enc)
        lim = [0.0, 0.45]
        ax.plot(lim, lim, color="black", lw=0.8)
        ax.set_xlabel("Monte-Carlo null accuracy (empirical purity)")
        ax.set_ylabel("Observed accuracy (20 seeds)")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.legend(frameon=False, fontsize=7)
        ax.set_title("Observed vs H1 null (bars = 95% null interval)", fontsize=9)
        fig.suptitle("Mechanism analysis of the label-shuffle anomaly (synthetic data)",
                     fontsize=9, y=1.02)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            p = plotdir / f"repl_fig2_mechanism.{ext}"
            fig.savefig(p, bbox_inches="tight")
            plots.append(str(p))
        plt.close(fig)

    if args.reanalyze:
        # fig1 keeps its executed-run bytes but must stay listed in the manifest
        for ext in ("png", "pdf"):
            p = plotdir / f"repl_fig1_distributions.{ext}"
            if p.exists():
                plots.insert(0, str(p))
    manifest = {
        "notice": NOTICE, "generated_at_unix": time.time(),
        "files": {}, "plots": plots, "n_failures": len(failures),
        "determinism_check": det,
    }
    for name, p in files.items():
        if p.exists():
            try:
                rel = str(p.relative_to(ROOT))
            except ValueError:
                rel = str(p)
            manifest["files"][name] = {"path": rel, "sha256": sha256_file(p)}
    (outdir / "replication_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    print("\n=== MECHANISM SUMMARY ===", flush=True)
    for r in mech_rows:
        print(f"  {r['encoding']} / {r['condition']}: acc={r['acc_mean']:.3f} "
              f"[{r['acc_ci_low']:.3f},{r['acc_ci_high']:.3f}] "
              f"purity={r['purity_mean']:.3f} fixed={r['fixed_points_mean']:.1f} "
              f"null={r['null_mean_of_means']:.3f} t={r['t_vs_chance']:.2f} "
              f"p={r['p_two_sided']:.3f}", flush=True)
    if failures:
        print(f"!! {len(failures)} failures", flush=True)
    print(f"\nWrote outputs to {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
