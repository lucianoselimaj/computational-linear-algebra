"""Controlled random edge deletion."""
import numpy as np
from scipy import sparse


class EdgePerturber:
    def __init__(self, rng):
        self.rng = rng

    def remove_edges(self, W, fraction):
        if not np.isfinite(fraction) or not 0 <= fraction <= 1:
            raise ValueError("Removed fraction must be in [0, 1]")
        W = sparse.csr_matrix(W)
        coo = W.tocoo()
        remove = int(round(fraction * coo.nnz))
        keep = np.ones(coo.nnz, dtype=bool)
        if remove:
            keep[self.rng.choice(coo.nnz, size=remove, replace=False)] = False
        return sparse.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=W.shape)
