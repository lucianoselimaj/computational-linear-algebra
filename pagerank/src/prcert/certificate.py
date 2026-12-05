"""A posteriori PageRank error bounds and rigorous ordered top-k certificates."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Certification:
    err_bound: float
    certified_prefix: int
    topk_certified: bool


class RankCertifier:
    def __init__(self, alpha, top_k, pair_threshold):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if pair_threshold not in ("l1_pair", "linf"):
            raise ValueError("pair_threshold must be 'l1_pair' or 'linf'")
        self.alpha = float(alpha)
        self.top_k = top_k
        self.pair_threshold = pair_threshold

    def error_bound(self, residual_l1):
        if not np.isfinite(residual_l1) or residual_l1 < 0:
            raise ValueError("Residual norm must be finite and nonnegative")
        return float(residual_l1) / (1 - self.alpha)

    def leading_order(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or self.top_k > len(x) or not np.all(np.isfinite(x)):
            raise ValueError("Scores must be finite and have at least top_k entries")
        return np.lexsort((np.arange(len(x)), -x))[:min(len(x), self.top_k + 1)]

    def assess(self, x, residual_l1):
        x = np.asarray(x, dtype=float)
        indices = self.leading_order(x)
        bound = self.error_bound(residual_l1)
        factor = 1 if self.pair_threshold == "l1_pair" else 2
        required_gaps = min(self.top_k, len(x) - 1)
        certified = 0
        for i in range(required_gaps):
            if x[indices[i]] - x[indices[i + 1]] > factor * bound:
                certified += 1
            else:
                break
        complete = certified == required_gaps
        # When k=n, there is no (n+1)th boundary: only n-1 gaps are needed.
        prefix = len(x) if complete and self.top_k == len(x) else certified
        return Certification(bound, prefix, complete)
