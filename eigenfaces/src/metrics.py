""" Variance, reconstruction, PRESS, and classification metrics """
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import KFold
try:
    from .pca_svd import EigenfacesPCA
except ImportError:
    from pca_svd import EigenfacesPCA

def explained_variance_table(pca: EigenfacesPCA) -> pd.DataFrame:
    """ Return a DataFrame summarizing the explained variance and cumulative variance of PCA components """
    ratios = pca.explained_variance_ratio_
    return pd.DataFrame({
        "component": np.arange(1, len(ratios) + 1),
        "explained_variance": pca.explained_variance_,
        "explained_variance_ratio": ratios,
        "cumulative_explained_variance": np.cumsum(ratios),
    })


def variance_dimension_summary(pca: EigenfacesPCA, thresholds=(0.80, 0.90, 0.95)) -> dict:
    """ Return a summary of PCA variance explained and dimensions required to reach thresholds """
    # Dimensions required to reach the specified variance thresholds.
    summary = {
        f"evr_{int(t * 100)}": pca.components_for_variance(t)
        for t in thresholds
    }
    eigenvalues = np.asarray(pca.explained_variance_)
    total_variance = float(np.sum(eigenvalues))
    n_features = pca.components_.shape[0]
    average_variance = total_variance / n_features
    summary["average_variance"] = int(
        np.sum(eigenvalues >= average_variance)
    )
    summary["average_variance_threshold"] = float(average_variance)
    summary["rank"] = int(pca.rank_)
    summary["n_features"] = int(n_features)
    return summary


def reconstruction_metrics(X, X_reconstructed) -> dict:
    """ Compute reconstruction error metrics between original and reconstructed data """
    residual = np.asarray(X) - np.asarray(X_reconstructed)
    per_sample_mse = np.mean(residual ** 2, axis=1)
    return {
        "mse": float(np.mean(residual ** 2)),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "relative_frobenius_error": float(
            np.linalg.norm(residual, "fro") / max(np.linalg.norm(X, "fro"), 1e-12)
        ),
        "mean_sample_mse": float(np.mean(per_sample_mse)),
    }

def reconstruction_curve(pca: EigenfacesPCA, X, dimensions) -> pd.DataFrame:
    """ Compute reconstruction metrics for a range of PCA dimensions """
    rows = []
    for m in sorted(set(int(v) for v in dimensions if 1 <= int(v) <= pca.rank_)):
        rec = pca.reconstruct(X, m)
        rows.append({"m": m, **reconstruction_metrics(X, rec)})
    return pd.DataFrame(rows)

def press_curve(X, dimensions, n_splits=5, seed=None, method=None):
    """Compute PRESS for a range of PCA dimensions using K-fold cross-validation."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")
    if len(X) < 2:
        raise ValueError("At least two samples are required.")
    if seed is None:
        raise ValueError("A random seed must be provided.")
    if method is None:
        raise ValueError("A PCA method must be provided.")
    n_splits = min(int(n_splits), len(X))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    dimensions = sorted({int(m) for m in dimensions if int(m) > 0})
    if not dimensions:
        raise ValueError("No valid PCA dimensions were provided.")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(kf.split(X))

    fold_models = []
    for train_idx, held_idx in folds:
        model = EigenfacesPCA(method=method, random_state=seed).fit(X[train_idx])
        fold_models.append((held_idx, model))

    common_rank = min(model.rank_ for _, model in fold_models)
    valid_dimensions = [m for m in dimensions if m <= common_rank]
    if not valid_dimensions:
        raise ValueError(
            f"No requested dimensions are available in every fold. "
            f"Minimum fold rank: {common_rank}."
        )
    totals = {m: 0.0 for m in valid_dimensions}
    total_samples = 0

    for held_idx, model in fold_models:
        X_held = X[held_idx]
        total_samples += len(held_idx)
        for m in valid_dimensions:
            X_reconstructed = model.reconstruct(X_held, m)
            residual = X_held - X_reconstructed
            totals[m] += float(np.sum(residual ** 2))

    return pd.DataFrame([
        {
            "m": m,
            "press": totals[m],
            "press_per_sample": totals[m] / total_samples
        }
        for m in valid_dimensions
    ])

def classification_metrics(y_true, y_pred, labels=None) -> dict:
    """ Compute classification metrics including accuracy, precision, recall, F1-score and confusion matrix """
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)])) if labels is None else labels
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
        "labels": np.asarray(labels),
    }