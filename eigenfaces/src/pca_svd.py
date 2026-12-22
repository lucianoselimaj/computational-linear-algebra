""" PCA/Eigenfaces implemented directly with compact or randomized SVD """
from __future__ import annotations
import numpy as np
from sklearn.utils.extmath import randomized_svd

class EigenfacesPCA:
    """ PCA for face vectors:
    --> Input convention: one image per row (N x d)
    --> Mathematical convention: A has one image per column (d x N)
    --> The columns of U from A_centered = U Sigma V.T are the eigenfaces """

    def __init__(self, method: str = "exact", random_state: int = 42, n_oversamples: int = 10,
                 n_iter: int = 5, max_components: int | None = None):
        self.method = method
        self.random_state = random_state
        self.n_oversamples = n_oversamples
        self.n_iter = n_iter
        self.max_components = max_components
        self.mean_ = None
        self.components_ = None
        self.singular_values_ = None
        self.n_samples_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.rank_ = 0

    def fit(self, X: np.ndarray):
        """ Fit PCA/Eigenfaces to the training data X (one image per row) """
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError("X must be a 2D array with at least two training samples.")
        self.n_samples_ = X.shape[0]
        self.mean_ = X.mean(axis=0)
        # A_centered stores face vectors as columns: d x N.
        A_centered = (X - self.mean_).T
        max_rank = min(A_centered.shape)
        requested_rank = max_rank if self.max_components is None else min(max_rank, int(self.max_components))
        if self.method == "exact":
            U, singular_values, _ = np.linalg.svd(A_centered, full_matrices=False)
            U, singular_values = U[:, :requested_rank], singular_values[:requested_rank]
        elif self.method == "randomized":
            U, singular_values, _ = randomized_svd(
                A_centered, n_components=requested_rank, n_oversamples=self.n_oversamples,
                n_iter=self.n_iter, random_state=self.random_state
            )
        else:
            raise ValueError("method must be 'exact' or 'randomized'.")

        tol = np.finfo(float).eps * max(A_centered.shape) * (singular_values[0] if len(singular_values) else 0)
        self.rank_ = int(np.sum(singular_values > tol))
        self.components_ = U[:, :self.rank_]
        self.singular_values_ = singular_values[:self.rank_]
        self.explained_variance_ = (self.singular_values_ ** 2 / (self.n_samples_ - 1))
        total_variance = (np.linalg.norm(A_centered, ord="fro") ** 2 / (self.n_samples_ - 1))
        self.explained_variance_ratio_ = (
            self.explained_variance_ / total_variance
            if total_variance > 0
            else np.zeros_like(self.explained_variance_)
        )
        return self

    def _check_fitted(self):
        if self.components_ is None:
            raise RuntimeError("Call fit before using the PCA model.")

    def transform(self, X: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """ Project the input data X onto the first n_components principal components """
        self._check_fitted()
        m = self.rank_ if n_components is None else int(n_components)
        if not 1 <= m <= self.rank_:
            raise ValueError(f"n_components must be between 1 and {self.rank_}.")
        return (np.asarray(X) - self.mean_) @ self.components_[:, :m]

    def inverse_transform(self, scores: np.ndarray, n_components: int | None = None) -> np.ndarray:
        """ Reconstruct the input data from the PCA scores using the first n_components principal components """
        self._check_fitted()
        scores = np.asarray(scores)
        if scores.ndim != 2:
            raise ValueError("scores must be a 2D array.")
        if n_components is None:
            m = scores.shape[1]
        else:
            m = int(n_components)
        if not 1 <= m <= self.rank_:
            raise ValueError(f"n_components must be between 1 and {self.rank_}.")
        if scores.shape[1] < m:
            raise ValueError("scores do not contain enough components.")
        return scores[:, :m] @ self.components_[:, :m].T + self.mean_

    def reconstruct(self, X: np.ndarray, n_components: int) -> np.ndarray:
        """ Reconstruct the input data X using the first n_components principal components """
        return self.inverse_transform(self.transform(X, n_components), n_components)

    def eigenfaces(self, n_components: int | None = None, image_shape=None) -> np.ndarray:
        """ Return the first n_components eigenfaces reshaped to image_shape (if provided) """
        self._check_fitted()
        m = self.rank_ if n_components is None else min(int(n_components), self.rank_)
        basis = self.components_[:, :m].T
        return basis.reshape((m, *image_shape)) if image_shape else basis

    def cumulative_variance(self) -> np.ndarray:
        """ Return the cumulative explained variance ratio for the principal components """
        self._check_fitted()
        return np.cumsum(self.explained_variance_ratio_)

    def components_for_variance(self, threshold: float) -> int:
        """Return the number of components needed to reach a variance threshold."""

        self._check_fitted()

        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1].")

        cumulative = self.cumulative_variance()

        if len(cumulative) == 0 or cumulative[-1] < threshold:
            raise ValueError(
                f"The requested variance threshold ({threshold:.1%}) "
                f"cannot be reached with the available components. "
                f"Maximum retained variance: {cumulative[-1]:.2%}."
            )

        return int(np.searchsorted(cumulative, threshold) + 1)

    def components_for_variance(self, threshold: float) -> int:
        """ Return the number of components needed to reach a variance threshold """
        self._check_fitted()
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1].")
        cumulative = self.cumulative_variance()
        if len(cumulative) == 0 or cumulative[-1] < threshold:
            raise ValueError(
                f"The requested variance threshold ({threshold:.1%}) "
                f"cannot be reached with the available components. "
                f"Maximum retained variance: {cumulative[-1]:.2%}."
            )
        return int(np.searchsorted(cumulative, threshold) + 1)

    def whiten(self, scores: np.ndarray, n_components: int, eps: float = 1e-6) -> np.ndarray:
        """ Whiten the PCA scores by dividing by the square root of the explained variance """
        variances = np.maximum(self.explained_variance_[:n_components], eps)
        return np.asarray(scores) / np.sqrt(variances)

def fit_pca(X_train, config: dict, random_state: int = 42) -> EigenfacesPCA:
    """ Fit PCA/Eigenfaces to training data, using config-specified method and parameters """
    cfg = config.get("pca_svd", {})
    model = EigenfacesPCA(
        method=cfg.get("method", "exact"), random_state=random_state,
        n_oversamples=config.get("extensions", {}).get("randomized_svd", {}).get("n_oversamples", 10),
        n_iter=config.get("extensions", {}).get("randomized_svd", {}).get("n_iter", 5)
    )
    return model.fit(X_train)