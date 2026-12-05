"""Implicit column-stochastic transition, Google operator and linear system."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator


def _probability_vector(vector, n, name):
    z = np.asarray(vector, dtype=np.float64)
    if z.shape != (n,) or not np.all(np.isfinite(z)) or np.any(z < 0):
        raise ValueError(f"{name} must be a finite nonnegative vector of shape ({n},)")
    if not np.isclose(z.sum(), 1.0, atol=10 * np.finfo(float).eps * n, rtol=0):
        raise ValueError(f"{name} must sum to 1")
    return z.copy()


class TransitionModel:
    def __init__(self, W):
        W = sparse.csr_matrix(W, dtype=float)
        if W.shape[0] != W.shape[1] or W.shape[0] == 0:
            raise ValueError("W must be a nonempty square adjacency matrix")
        if np.any(W.data < 0):
            raise ValueError("W cannot have negative entries")
        self.n = W.shape[0]
        outdegree = np.asarray(W.sum(axis=1)).ravel()
        self.d = (outdegree == 0).astype(float)
        inverse = np.divide(1.0, outdegree, out=np.zeros(self.n), where=outdegree != 0)
        self.S = (W.T @ sparse.diags(inverse, format="csr")).tocsr()
        self.n_dangling = int(self.d.sum())
        self.nnz = self.S.nnz

    def column_sum_error(self):
        # Summing the implicit dangling correction adds one to each zero column.
        sums = np.asarray(self.S.sum(axis=0)).ravel() + self.d
        return float(np.max(np.abs(sums - 1.0)))


def build_vectors(n, model_cfg):
    if n < 1:
        raise ValueError("n must be positive")
    info = model_cfg["personalization"]
    kind = info["type"]
    v = np.full(n, 1.0 / n)
    if kind == "focused":
        node, eta = info["node"], float(info["eta"])
        if not isinstance(node, int) or not 0 <= node < n or not 0 <= eta < 1:
            raise ValueError("Invalid personalization node or eta")
        v *= 1.0 - eta
        v[node] += eta
    elif kind != "uniform":
        raise ValueError(f"Unknown personalization type: {kind}")
    dangling = model_cfg["dangling_distribution"]
    if dangling == "uniform":
        u = np.full(n, 1.0 / n)
    elif dangling == "personalization":
        u = v.copy()
    else:
        raise ValueError(f"Unknown dangling distribution: {dangling}")
    return v, u


class GoogleOperator:
    def __init__(self, model, alpha, v, u):
        if not 0 < alpha < 1:
            raise ValueError("alpha must satisfy 0 < alpha < 1")
        self.model = model
        self.n = model.n
        self.alpha = float(alpha)
        self.v = _probability_vector(v, self.n, "v")
        self.u = _probability_vector(u, self.n, "u")
        self.matvecs = 0
        self.system_matvecs = 0

    def _check(self, x):
        z = np.asarray(x, dtype=np.float64)
        if z.shape != (self.n,):
            raise ValueError(f"Vector must have shape ({self.n},)")
        return z

    def transition(self, z):
        z = self._check(z)
        return self.model.S @ z + self.u * np.dot(self.model.d, z)

    def apply(self, x):
        x = self._check(x)
        self.matvecs += 1
        return self.alpha * self.transition(x) + (1 - self.alpha) * self.v * x.sum()

    def system_apply(self, z):
        z = self._check(z)
        self.system_matvecs += 1
        return z - self.alpha * self.transition(z)

    def rhs(self):
        return (1 - self.alpha) * self.v

    def as_linear_operator(self):
        return LinearOperator((self.n, self.n), matvec=self.apply, dtype=np.float64)

    def dense_P(self):
        """Dense representation solely for tiny unit tests, never production runs."""
        return self.model.S.toarray() + np.outer(self.u, self.model.d)
