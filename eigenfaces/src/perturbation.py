""" Functions for perturbing images and evaluating sensitivity of PCA-based classifiers """
from __future__ import annotations
import numpy as np
import pandas as pd
try:
    from .pca_svd import EigenfacesPCA
    from .classifiers import PCANearestNeighbor
except ImportError:
    from pca_svd import EigenfacesPCA
    from classifiers import PCANearestNeighbor

def add_horizontal_lighting(X, image_shape, strength):
    """ Add a centered horizontal intensity gradient, then clip to [0, 1] """
    X = np.asarray(X, dtype=float)
    h, w = image_shape
    gradient = np.linspace(-float(strength), float(strength), w)[None, :]
    field = np.repeat(gradient, h, axis=0).reshape(1, -1)
    return np.clip(X + field, 0.0, 1.0)

def apply_occlusion(X, image_shape, region, fill_value=0.0):
    """ Replace a relative rectangular region [y1,y2,x1,x2] in every image with a constant value. """
    X = np.asarray(X, dtype=float)
    h, w = image_shape
    y1, y2, x1, x2 = region
    iy1, iy2 = int(y1 * h), max(int(y1 * h) + 1, int(y2 * h))
    ix1, ix2 = int(x1 * w), max(int(x1 * w) + 1, int(x2 * w))
    images = X.reshape(-1, h, w).copy()
    images[:, iy1:iy2, ix1:ix2] = fill_value
    return images.reshape(len(X), -1)

def lighting_sensitivity(X_train, y_train, X_eval, y_eval, image_shape, strengths,
                         dimensions, seed=42):
    """ Evaluate accuracy of PCA-based classifiers on images with added horizontal lighting gradients """
    rows = []
    for strength in strengths:
        Xp = add_horizontal_lighting(X_eval, image_shape, strength)
        pca = EigenfacesPCA(random_state=seed).fit(X_train)
        for m in dimensions:
            if m <= pca.rank_:
                clf = PCANearestNeighbor(pca, n_components=m).fit(X_train, y_train)
                rows.append({"strength": strength, "m": m,
                             "accuracy": float(np.mean(clf.predict(Xp) == y_eval))})
    return pd.DataFrame(rows)

def occlusion_sensitivity(X_train, y_train, X_eval, y_eval, image_shape, regions,
                          fill_value=0.0, dimensions=(10, 20, 50), seed=42):
    """ Evaluate accuracy of PCA-based classifiers on images with occluded rectangular regions """
    rows = []
    pca = EigenfacesPCA(random_state=seed).fit(X_train)
    for name, region in regions.items():
        Xp = apply_occlusion(X_eval, image_shape, region, fill_value)
        for m in dimensions:
            if m <= pca.rank_:
                clf = PCANearestNeighbor(pca, n_components=m).fit(X_train, y_train)
                rows.append({"region": name, "m": m,
                             "accuracy": float(np.mean(clf.predict(Xp) == y_eval))})
    return pd.DataFrame(rows)

def sample_count_sensitivity(X, y, samples_per_class, n_repeats=10, dimensions=(10, 20, 50), seed=42):
    """ Evaluate accuracy of PCA-based classifiers when varying the number of training samples per class """
    X, y = np.asarray(X), np.asarray(y)
    rows = []
    classes = np.unique(y)
    for n_per_class in samples_per_class:
        for repeat in range(n_repeats):
            rng = np.random.default_rng(seed + repeat * 1009 + int(n_per_class))
            train_idx = []
            test_idx = []
            for c in classes:
                idx = np.flatnonzero(y == c)
                if len(idx) <= n_per_class:
                    raise ValueError(f"Class {c} has only {len(idx)} images; cannot reserve a holdout.")
                chosen = rng.permutation(idx)
                train_idx.extend(chosen[:n_per_class])
                test_idx.extend(chosen[n_per_class:])
            Xtr, ytr = X[train_idx], y[train_idx]
            Xte, yte = X[test_idx], y[test_idx]
            pca = EigenfacesPCA(random_state=seed + repeat).fit(Xtr)
            for m in dimensions:
                if m <= pca.rank_:
                    clf = PCANearestNeighbor(pca, n_components=m).fit(Xtr, ytr)
                    rows.append({"samples_per_class": n_per_class, "repeat": repeat,
                                 "m": m, "accuracy": float(np.mean(clf.predict(Xte) == yte))})
    return pd.DataFrame(rows)

def leave_one_lighting_out(dataset, split, config, classifier_dimensions=(20, 50)):
    """ Evaluate accuracy of PCA-based classifiers when holding out images with a specific lighting condition """
    lighting = dataset.conditions.get("lighting")
    if lighting is None or np.all(lighting == "unknown"):
        return pd.DataFrame()
    rows = []
    train_global = split.train_indices
    for condition in sorted(set(lighting)):
        if condition == "unknown":
            continue
        held = split.test_indices[lighting[split.test_indices] == condition]
        if len(held) == 0:
            continue
        train = train_global[lighting[train_global] != condition]
        if len(train) < 2:
            continue
        Xtr, ytr = dataset.X[train], dataset.y[train]
        Xte, yte = dataset.X[held], dataset.y[held]
        pca = EigenfacesPCA(random_state=config.get("experiment", {}).get("seed", 42)).fit(Xtr)
        for m in classifier_dimensions:
            if m <= pca.rank_:
                clf = PCANearestNeighbor(pca, n_components=m).fit(Xtr, ytr)
                rows.append({"held_out_lighting": condition, "m": m,
                             "accuracy": float(np.mean(clf.predict(Xte) == yte))})
    return pd.DataFrame(rows)