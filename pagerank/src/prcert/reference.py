"""Library baselines: dense linear solve, GMRES and Arnoldi eigs."""
from dataclasses import dataclass
import inspect

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, gmres

from common.timing import Timer


@dataclass
class ReferenceSolution:
    x: np.ndarray
    method: str
    matvecs: int
    seconds: float
    residual_l1: float
    error_bound: float
    eigenvalue: float | None = None


class ReferenceSolver:
    def __init__(self, operator, config, rng):
        self.op = operator
        self.config = config
        self.rng = rng

    @staticmethod
    def truth_error_bound(op, x):
        r = op.rhs() - op.system_apply(x)
        return float(np.linalg.norm(r, 1) / (1 - op.alpha))

    def _record(self, x, method, count, seconds, eigenvalue=None):
        residual = float(np.linalg.norm(self.op.rhs() - self.op.system_apply(x), 1))
        return ReferenceSolution(x=x, method=method, matvecs=count, seconds=seconds,
                                 residual_l1=residual, error_bound=residual / (1 - self.op.alpha),
                                 eigenvalue=eigenvalue)

    def dense(self):
        if self.op.n > self.config["dense_max_n"]:
            raise ValueError("Dense reference disabled above dense_max_n")
        before = self.op.system_matvecs
        with Timer() as timer:
            identity = np.eye(self.op.n)
            A = np.column_stack([self.op.system_apply(identity[:, i]) for i in range(self.op.n)])
            x = np.linalg.solve(A, self.op.rhs())
        return self._record(x, "dense", self.op.system_matvecs - before, timer.seconds)

    def gmres(self, atol_override=None):
        n = self.op.n
        before = self.op.system_matvecs
        A = LinearOperator((n, n), matvec=self.op.system_apply, dtype=float)
        atol = self.config["gmres"]["atol"] if atol_override is None else atol_override
        if not np.isfinite(atol) or atol <= 0:
            raise ValueError("GMRES absolute 2-norm tolerance must be positive")
        args = {"restart": self.config["gmres"]["restart"],
                "maxiter": self.config["gmres"]["maxiter"],
                "atol": atol}
        signature = inspect.signature(gmres).parameters
        if "rtol" in signature:
            args["rtol"] = 0.0
        else:
            # Older SciPy uses 'tol' rather than 'rtol'.
            args["tol"] = 0.0
        with Timer() as timer:
            x, info = gmres(A, self.op.rhs(), **args)
        if info != 0:
            raise RuntimeError(f"GMRES did not converge (info={info})")
        return self._record(x, "gmres", self.op.system_matvecs - before, timer.seconds)

    def arnoldi(self):
        if self.op.n <= 2:
            raise ValueError("ARPACK eigs on a LinearOperator requires n > 2")
        before = self.op.matvecs
        v0 = self.rng.random(self.op.n)
        v0 /= np.linalg.norm(v0)
        with Timer() as timer:
            values, vectors = eigs(self.op.as_linear_operator(), k=1, which="LM", v0=v0,
                                   tol=self.config["arnoldi"]["tol"],
                                   maxiter=self.config["arnoldi"]["maxiter"])
        count = self.op.matvecs - before
        value = values[0]
        check_tol = self.config["arnoldi"]["eigenvalue_tol"]
        if abs(value - 1) > check_tol:
            raise RuntimeError(f"Arnoldi returned eigenvalue {value}, not eigenvalue 1")
        x_complex = vectors[:, 0]
        if np.max(np.abs(x_complex.imag)) > check_tol:
            raise RuntimeError("Arnoldi returned a non-real principal eigenvector")
        x = x_complex.real
        x = x / x.sum()
        return self._record(x, "arnoldi", count, timer.seconds, float(value.real))

    def ground_truth(self):
        return self.dense() if self.op.n <= self.config["dense_max_n"] else self.gmres()
