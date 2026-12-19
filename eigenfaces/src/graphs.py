""" Publication-ready visualizations for the Eigenfaces experiments """
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

def _save(fig, path=None):
    """ Save a figure to disk if a path is provided, otherwise return the figure object """
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig

def plot_face(image, title="", ax=None, cmap="gray"):
    """ Plot a single face image with a title """
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(image, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
    return ax

def plot_mean_face(mean_face, image_shape, path=None):
    """ Plot the mean face image """
    fig, ax = plt.subplots(figsize=(4, 4))
    plot_face(mean_face.reshape(image_shape), "Mean face", ax)
    return _save(fig, path)

def plot_eigenfaces(pca, image_shape, n_components=12, path=None):
    """ Plot the leading eigenfaces from PCA """
    n = min(n_components, pca.rank_)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    axes = np.asarray(axes).reshape(-1)
    for i in range(n):
        face = pca.components_[:, i].reshape(image_shape)
        # Eigenfaces are signed directions, not ordinary grayscale photographs.
        vmax = np.max(np.abs(face)) or 1.0
        axes[i].imshow(face, cmap="seismic", vmin=-vmax, vmax=vmax)
        axes[i].set_title(f"PC {i + 1}")
        axes[i].axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Leading eigenfaces")
    fig.tight_layout()
    return _save(fig, path)

def plot_variance(pca, path=None):
    """ Plot the cumulative explained variance of PCA """
    cumulative = pca.cumulative_variance()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(cumulative) + 1), cumulative, marker=".", ms=3)
    for threshold in (0.80, 0.90, 0.95):
        ax.axhline(threshold, linestyle="--", label=f"{threshold:.0%}")
    ax.set(xlabel="Number of principal components", ylabel="Cumulative explained variance",
           ylim=(0, 1.02), title="Explained variance")
    ax.grid(alpha=0.25)
    ax.legend()
    return _save(fig, path)

def plot_reconstruction_grid(original, reconstructed_by_m, image_shape, path=None, sample_index=0):
    """ Plot a grid of original and reconstructed images for different numbers of principal components """
    dims = list(reconstructed_by_m)
    fig, axes = plt.subplots(1, len(dims) + 1, figsize=(3 * (len(dims) + 1), 3))
    axes[0].imshow(original[sample_index].reshape(image_shape), cmap="gray")
    axes[0].set_title("Original")
    axes[0].axis("off")
    for ax, m in zip(axes[1:], dims):
        ax.imshow(reconstructed_by_m[m][sample_index].reshape(image_shape), cmap="gray")
        ax.set_title(f"m = {m}")
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, path)

def plot_confusion(y_true, y_pred, labels, title, path=None):
    """ Plot a confusion matrix for classification results """
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, display_labels=labels,
        xticks_rotation=45, cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)

def plot_curve(frame: pd.DataFrame, x, y, title, xlabel, ylabel, path=None, hue=None):
    """ Plot a curve from a DataFrame with optional grouping by hue """
    fig, ax = plt.subplots(figsize=(8, 5))
    if hue and hue in frame:
        for key, group in frame.groupby(hue):
            ax.plot(group[x], group[y], marker="o", label=str(key))
        ax.legend(title=hue)
    else:
        ax.plot(frame[x], frame[y], marker="o")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, path)

def plot_pc_diagnostics(X_train, pca, image_shape, max_pcs=50, path=None):
    """ Plot correlations between PCA scores and physical proxies of the images """
    h, w = image_shape
    images = X_train.reshape(-1, h, w)
    proxies = {
        "mean_intensity": images.mean(axis=(1, 2)),
        "horizontal_gradient": np.mean(np.abs(np.diff(images, axis=2)), axis=(1, 2)),
        "vertical_gradient": np.mean(np.abs(np.diff(images, axis=1)), axis=(1, 2)),
        "border_intensity": np.mean(np.concatenate([
            images[:, 0, :], images[:, -1, :], images[:, :, 0], images[:, :, -1]
        ], axis=1), axis=1),
    }
    scores = pca.transform(X_train, min(max_pcs, pca.rank_))
    rows = []
    for j in range(scores.shape[1]):
        for name, values in proxies.items():
            corr = np.corrcoef(scores[:, j], values)[0, 1]
            rows.append((j + 1, name, corr))
    frame = pd.DataFrame(rows, columns=["component", "proxy", "correlation"])
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, group in frame.groupby("proxy"):
        ax.plot(group.component, group.correlation, marker=".", label=name)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set(xlabel="Principal component", ylabel="Pearson correlation",
           title="Physical-proxy correlations of PCA scores")
    ax.legend()
    ax.grid(alpha=0.25)
    return _save(fig, path), frame

def plot_score_pairs(scores, labels, pairs, path_dir=None):
    """ Plot scatter plots of PCA scores for specified pairs of components """
    outputs = []
    labels = np.asarray(labels)
    for first, second in pairs:
        if max(first, second) >= scores.shape[1]:
            continue
        fig, ax = plt.subplots(figsize=(7, 5))
        for identity in np.unique(labels):
            mask = labels == identity
            ax.scatter(scores[mask, first], scores[mask, second], s=18, alpha=0.7,
                       label=str(identity))
        ax.set(xlabel=f"PC {first + 1}", ylabel=f"PC {second + 1}",
               title=f"PCA score projection: PC {first + 1} vs PC {second + 1}")
        if len(np.unique(labels)) <= 15:
            ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small")
        ax.grid(alpha=0.2)
        out = None
        if path_dir:
            out = Path(path_dir) / f"score_pc_{first+1}_{second+1}.png"
        _save(fig, out)
        outputs.append(fig)
    return outputs