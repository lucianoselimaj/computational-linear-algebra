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

def variance_dimension_summary(pca: EigenfacesPCA, thresholds=(0.80, 0.90, 0.95),
                               average_mode="nonzero_rank") -> dict:
    """ Return a summary of the number of components needed to reach specified variance thresholds """
    summary = {f"evr_{int(t*100)}": pca.components_for_variance(t) for t in thresholds}
    total = float(np.sum(pca.explained_variance_))
    denominator = pca.rank_ if average_mode == "nonzero_rank" else pca.components_.shape[0]
    average_variance = total / max(denominator, 1)
    summary["average_variance"] = int(np.sum(pca.explained_variance_ >= average_variance))
    summary["rank"] = int(pca.rank_)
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

def press_curve(X, dimensions, n_splits=5, seed=42, method="exact") -> pd.DataFrame:
    """ Compute the K-fold PRESS (Prediction Residual Error Sum of Squares) for a range of PCA dimensions """
    X = np.asarray(X)
    kf = KFold(n_splits=min(n_splits, len(X)), shuffle=True, random_state=seed)
    totals = {int(m): 0.0 for m in dimensions if int(m) > 0}
    counts = {int(m): 0 for m in dimensions if int(m) > 0}
    for train_idx, held_idx in kf.split(X):
        fold_model = EigenfacesPCA(method=method, random_state=seed).fit(X[train_idx])
        for m in list(totals):
            if m <= fold_model.rank_:
                rec = fold_model.reconstruct(X[held_idx], m)
                totals[m] += float(np.sum((X[held_idx] - rec) ** 2))
                counts[m] += X[held_idx].shape[0]
    return pd.DataFrame([
        {"m": m, "press": totals[m], "press_per_sample": totals[m] / counts[m] if counts[m] else np.nan}
        for m in sorted(totals)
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