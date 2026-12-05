"""Student-written PageRank fixed-point (unit-step Richardson) iteration."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.timing import Timer


@dataclass
class SolveResult:
    x: np.ndarray
    history: pd.DataFrame
    converged: bool
    iterations: int
    matvecs: int
    seconds: float


class PowerIterationSolver:
    def __init__(self, operator, certifier, tol_l1, max_iter, renormalize):
        if not np.isfinite(tol_l1) or tol_l1 <= 0 or int(max_iter) != max_iter or max_iter < 0:
            raise ValueError("Invalid residual tolerance or iteration cap")
        if certifier.top_k > operator.n or certifier.alpha != operator.alpha:
            raise ValueError("Certificate and operator have incompatible parameters")
        self.op = operator
        self.certifier = certifier
        self.tol_l1 = float(tol_l1)
        self.max_iter = int(max_iter)
        self.renormalize = bool(renormalize)

    def run(self, x0, truth=None):
        x = np.asarray(x0, dtype=float).copy()
        if x.shape != (self.op.n,) or np.any(x < 0) or not np.all(np.isfinite(x)):
            raise ValueError("x0 must be a nonnegative finite probability vector")
        if not np.isclose(x.sum(), 1, atol=10 * np.finfo(float).eps * len(x), rtol=0):
            raise ValueError("x0 must sum to 1")
        if truth is not None:
            truth = np.asarray(truth, dtype=float)
            if truth.shape != x.shape:
                raise ValueError("truth must match x0 shape")
            truth_order = self.certifier.leading_order(truth)[:self.certifier.top_k]
        rows = []
        before = self.op.matvecs
        with Timer() as timer:
            for k in range(self.max_iter + 1):
                next_x = self.op.apply(x)
                # For non-unit-mass x, Gx-x differs from b-Ax by the mass correction.
                r = next_x - x + (1 - self.op.alpha) * self.op.v * (1 - x.sum())
                residual = float(np.linalg.norm(r, 1))
                result = self.certifier.assess(x, residual)
                mass_error = abs(x.sum() - 1.0)
                row = {"iter": k, "residual_l1": residual, "err_bound": result.err_bound,
                       "certified_prefix": result.certified_prefix,
                       "topk_certified": result.topk_certified, "mass_error": mass_error,
                       "min_entry": float(x.min())}
                if truth is not None:
                    row["true_l1_error"] = float(np.linalg.norm(x - truth, 1))
                    row["topk_matches_truth"] = bool(np.array_equal(
                        self.certifier.leading_order(x)[:self.certifier.top_k], truth_order))
                rows.append(row)
                # Keep observing until both goals are reached, or until the iteration cap.
                if residual <= self.tol_l1 and result.topk_certified:
                    break
                if k == self.max_iter:
                    break
                x = next_x
                if self.renormalize:
                    total = x.sum()
                    if total <= 0:
                        raise ArithmeticError("Cannot normalize a zero-mass iterate")
                    x = x / total
        history = pd.DataFrame(rows)
        return SolveResult(x, history, bool(history.iloc[-1].residual_l1 <= self.tol_l1),
                           k, self.op.matvecs - before, timer.seconds)
