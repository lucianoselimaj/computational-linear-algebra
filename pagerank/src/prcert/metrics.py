"""Vector and ranking diagnostics; true-order metrics use an external reference."""
import numpy as np
from scipy.stats import kendalltau


def _order(scores):
    z = np.asarray(scores, dtype=float)
    if z.ndim != 1:
        raise ValueError("Scores must be one-dimensional")
    return np.lexsort((np.arange(len(z)), -z))


def top_k_overlap(a, b, k):
    if len(a) != len(b) or not 1 <= k <= len(a):
        raise ValueError("Invalid ranking lengths or top-k")
    return len(set(_order(a)[:k]) & set(_order(b)[:k])) / k


def kendall(a, b):
    if len(a) != len(b):
        raise ValueError("Rankings have different lengths")
    correlation = kendalltau(a, b).statistic
    return float(correlation)  # nan is meaningful for constant-score rankings.


def l1_distance(a, b):
    if np.shape(a) != np.shape(b):
        raise ValueError("Vector shapes differ")
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), 1))


def first_iter_below(history, tolerance, column="residual_l1"):
    selected = history.loc[history[column] <= tolerance, "iter"]
    return int(selected.iloc[0]) if not selected.empty else None


def first_iter_true(history, column="topk_matches_truth"):
    if column not in history:
        return None
    selected = history.loc[history[column] == True, "iter"]  # noqa: E712
    return int(selected.iloc[0]) if not selected.empty else None


def first_iter_stably_true(history, column="topk_matches_truth"):
    """First iteration correct through the *observed* history; no future guarantee."""
    if column not in history:
        return None
    values = (history[column] == True).to_numpy()  # noqa: E712
    stable = np.logical_and.accumulate(values[::-1])[::-1]
    candidates = np.flatnonzero(stable)
    return int(history.iloc[candidates[0]]["iter"]) if len(candidates) else None
