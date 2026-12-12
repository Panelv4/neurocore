from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np


def confusion_matrix(y_true: List[str], y_pred: List[str], labels: List[str]) -> List[List[int]]:
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0 for _ in labels] for _ in labels]
    for yt, yp in zip(y_true, y_pred):
        if yt in idx and yp in idx:
            m[idx[yt]][idx[yp]] += 1
    return m


def classification_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    labels = list(labels)
    n = len(y_true)
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    acc = correct / n if n else 0.0
    # per-class precision/recall/f1
    per_class = {}
    f1s = []
    for label in labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp == label)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != label and yp == label)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == label and yp != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[label] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
        f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "n": n,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels),
        "labels": labels,
    }


def _metric_value(y_true: List[str], y_pred: List[str], labels: List[str], metric: str) -> float:
    if not y_true:
        return 0.0
    if metric == "accuracy":
        return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)
    if metric == "macro_f1":
        return float(classification_metrics(y_true, y_pred, labels)["macro_f1"])
    raise ValueError(f"Unsupported metric: {metric}")


def bootstrap_confidence_interval(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
    metric: str = "accuracy",
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    """Bootstrap CI for a metric over paired (y_true, y_pred) test examples.

    Resamples test examples with replacement (independent trial assumption).
    Uses percentile interval. For small n this is an approximate uncertainty
    summary, not a proof of significance.
    """
    n = len(y_true)
    if n == 0:
        return {"metric": metric, "mean": None, "low": None, "high": None, "n_boot": n_boot, "confidence": confidence, "n": 0}
    rng = np.random.default_rng(seed)
    values = []
    yt = list(y_true)
    yp = list(y_pred)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s_true = [yt[i] for i in idx]
        s_pred = [yp[i] for i in idx]
        values.append(_metric_value(s_true, s_pred, labels, metric))
    arr = np.asarray(values, dtype=np.float64)
    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(arr, alpha))
    high = float(np.quantile(arr, 1.0 - alpha))
    return {
        "metric": metric,
        "mean": float(np.mean(arr)),
        "low": low,
        "high": high,
        "confidence": confidence,
        "n_boot": int(n_boot),
        "n": n,
        "method": "percentile_bootstrap",
    }


def classification_metrics_with_ci(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str],
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Dict[str, Any]:
    m = classification_metrics(y_true, y_pred, labels)
    m["confidence_intervals"] = {
        "accuracy": bootstrap_confidence_interval(y_true, y_pred, labels, metric="accuracy", n_boot=n_boot, confidence=confidence, seed=seed),
        "macro_f1": bootstrap_confidence_interval(y_true, y_pred, labels, metric="macro_f1", n_boot=n_boot, confidence=confidence, seed=seed + 1),
    }
    m["ci_note"] = "Bootstrap CIs resample test trials with replacement; approximate for small n and not a substitute for independent replication."
    return m
