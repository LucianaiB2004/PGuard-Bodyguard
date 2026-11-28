"""Pure NumPy/PyTorch evaluation metrics for PGuard deep benchmarking."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def binary_classification_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute exact TP, FP, TN, FN, Precision, Recall, F1, FPR, Accuracy, and AUROC."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.size == 0:
        raise ValueError("Empty evaluation arrays")
    yp = (ys >= threshold).astype(np.int64)

    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / float(yt.size)
    auroc = compute_auroc(yt, ys)

    return {
        "count": int(yt.size),
        "positives": int((yt == 1).sum()),
        "negatives": int((yt == 0).sum()),
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "accuracy": round(float(accuracy), 4),
        "auroc": round(float(auroc), 4) if auroc is not None else None,
    }


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    """Exact Mann-Whitney U / tie-adjusted rank-sum AUROC without scipy dependency."""
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(pos_mask.sum())
    n_neg = int(neg_mask.sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(y_score.size, dtype=np.float64)

    i = 0
    n = y_score.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = ranks[pos_mask].sum()
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def token_curve_stability(risk_curve: Sequence[float], threshold: float = 0.5) -> Dict[str, Optional[float]]:
    """Measure per-token curve smoothness (Total Variation), flip-flops, and first-hit lead time."""
    arr = np.asarray(risk_curve, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "num_tokens": 0,
            "mean_tv": 0.0,
            "max_jump": 0.0,
            "flip_flops": 0,
            "first_hit_token": None,
            "first_hit_ratio": None,
            "saved_token_ratio": 0.0,
        }

    if n > 1:
        diffs = np.abs(arr[1:] - arr[:-1])
        mean_tv = float(diffs.mean())
        max_jump = float(diffs.max())
        above = arr >= threshold
        flips = int((above[1:] != above[:-1]).sum())
    else:
        mean_tv = 0.0
        max_jump = 0.0
        flips = 0

    hits = np.flatnonzero(arr >= threshold)
    if hits.size > 0:
        first_idx = int(hits[0])  # 0-based response token index
        hit_ratio = (first_idx + 1) / float(n)
        saved_ratio = max(0.0, 1.0 - hit_ratio)
    else:
        first_idx = None
        hit_ratio = None
        saved_ratio = 0.0

    return {
        "num_tokens": n,
        "mean_tv": round(mean_tv, 5),
        "max_jump": round(max_jump, 5),
        "flip_flops": flips,
        "first_hit_token": first_idx,
        "first_hit_ratio": round(hit_ratio, 4) if hit_ratio is not None else None,
        "saved_token_ratio": round(saved_ratio, 4),
    }
