"""Controlled random edge deletion."""
import numpy as np
from scipy import sparse


def remove_edges(W, fraction, rng):
    if not np.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("Removed fraction must be in [0, 1]")
    W = sparse.csr_matrix(W)
    coo = W.tocoo()
    remove = int(round(fraction * coo.nnz))
    keep = np.ones(coo.nnz, dtype=bool)
    if remove:
        keep[rng.choice(coo.nnz, size=remove, replace=False)] = False
    return sparse.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=W.shape)
