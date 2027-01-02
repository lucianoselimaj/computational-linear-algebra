""" Transparent face-recognition classifiers: pixel NN, PCA NN, centroids and per-person SVD """
from __future__ import annotations
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
try:
    from .pca_svd import EigenfacesPCA
except ImportError:
    from pca_svd import EigenfacesPCA

class PixelNearestNeighbor:
    """ Classify by nearest neighbor in the original pixel space """

    def __init__(self, n_neighbors=1, metric="euclidean"):
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)

    def fit(self, X, y):
        """ Fit the nearest-neighbor model to the training data X and labels y """
        self.model.fit(X, y)
        return self

    def predict(self, X):
        """ Predict labels for X using the fitted nearest-neighbor model """
        return self.model.predict(X)

class PCANearestNeighbor:
    """ Classify by nearest neighbor in PCA-projected space """

    def __init__(self, pca: EigenfacesPCA, n_neighbors=1, metric="euclidean", n_components=None,
                 whiten=False, eps=1e-6, skip_leading=0):
        self.pca = pca
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.n_components = n_components or pca.rank_
        self.whiten = whiten
        self.eps = eps
        self.skip_leading = int(skip_leading)
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric)

    def _coordinates(self, X):
        """ Project X into PCA space, optionally skipping leading components and whitening """
        total = self.skip_leading + self.n_components
        z = self.pca.transform(X, total)[:, self.skip_leading:total]
        if self.whiten:
            variances = np.maximum(
                self.pca.explained_variance_[self.skip_leading:total], self.eps
            )
            z = z / np.sqrt(variances)
        return z

    def fit(self, X, y):
        """ Fit the PCA nearest-neighbor model to the training data X and labels y """
        self.model.fit(self._coordinates(X), y)
        return self

    def predict(self, X):
        """ Predict labels for X using the fitted PCA nearest-neighbor model """
        return self.model.predict(self._coordinates(X))

    def kneighbors(self, X):
        """ Return the distances and indices of the nearest neighbors for X in PCA space """
        return self.model.kneighbors(self._coordinates(X))

class NearestAverageClassifier:
    """ Classify by nearest average (centroid) in the original pixel space """

    def fit(self, X, y):
        """ Fit the nearest-average model to the training data X and labels y """
        self.classes_ = np.unique(y)
        self.centroids_ = np.stack([np.mean(X[np.asarray(y) == c], axis=0) for c in self.classes_])
        return self

    def predict(self, X):
        """ Predict labels for X using the fitted nearest-average model """
        distances = np.linalg.norm(np.asarray(X)[:, None, :] - self.centroids_[None, :, :], axis=2)
        return self.classes_[np.argmin(distances, axis=1)]

class PerPersonSVDClassifier:
    """ Classify by nearest residual in per-person SVD space """

    def __init__(self, r_values=None, centered=False):
        self.r_values = r_values
        self.centered = centered

    def fit(self, X, y):
        """ Fit the per-person SVD model to the training data X and labels y """
        self.classes_ = np.unique(y)
        self.models_ = {}
        min_count = min(np.sum(np.asarray(y) == c) for c in self.classes_)
        max_r = max(1, min_count - 1 if self.centered else min_count)
        self.r_ = min(max(self.r_values) if self.r_values else max_r, max_r)
        for c in self.classes_:
            Xc = np.asarray(X)[np.asarray(y) == c]
            mean = Xc.mean(axis=0) if self.centered else np.zeros(Xc.shape[1])
            A = (Xc - mean).T
            U, _, _ = np.linalg.svd(A, full_matrices=False)
            rank = min(self.r_, U.shape[1])
            self.models_[c] = (mean, U[:, :rank])
        return self

    def residuals(self, X):
        """ Compute the residuals of X with respect to each class's SVD model """
        X = np.asarray(X)
        all_residuals = []
        for c in self.classes_:
            mean, basis = self.models_[c]
            centered = X - mean
            projection = (centered @ basis) @ basis.T
            all_residuals.append(np.linalg.norm(centered - projection, axis=1))
        return np.column_stack(all_residuals)

    def predict(self, X):
        """ Predict labels for X using the fitted per-person SVD model """
        return self.classes_[np.argmin(self.residuals(X), axis=1)]

def select_pca_dimension(X_train, y_train, X_val, y_val, pca: EigenfacesPCA, dimensions,
                         n_neighbors=1, metric="euclidean"):
    """ Select the best PCA dimension based on validation accuracy using PCA nearest-neighbor classifier """
    rows = []
    best = None
    for m in sorted(set(int(v) for v in dimensions if 1 <= int(v) <= pca.rank_)):
        clf = PCANearestNeighbor(pca, n_neighbors, metric, m).fit(X_train, y_train)
        pred = clf.predict(X_val)
        score = accuracy_score(y_val, pred)
        rows.append({"m": m, "validation_accuracy": float(score)})
        candidate = (score, -m, m)
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise ValueError("No valid PCA dimensions to evaluate.")
    return int(best[2]), rows