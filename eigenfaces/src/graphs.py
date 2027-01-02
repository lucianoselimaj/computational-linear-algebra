""" Plotting utilities for PCA and eigenfaces analysis """
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
import pandas as pd
from sklearn.metrics import confusion_matrix
_THEME = "seaborn-v0_8-whitegrid"

def _save(fig, path=None):
    """ Save a figure to a file if a path is provided, otherwise return the figure """
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.12)
    return fig

def _frame_image(ax, color="0.75", lw=0.9):
    """ Add a clean frame around an image plot """
    ax.grid(False)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(visible=True, edgecolor=color, linewidth=lw)

def plot_face(image, title="", ax=None, cmap="gray"):
    """ Plot a single face image with a clean frame and title"""
    with plt.style.context(_THEME):
        if ax is None:
            _, ax = plt.subplots(figsize=(3.2, 3.4), constrained_layout=True)
        ax.imshow(image, cmap=cmap)
        if title:
            ax.set_title(title, fontweight="semibold", pad=6)
        _frame_image(ax)
    return ax

def plot_mean_face(mean_face, image_shape, path=None):
    """ Plot the mean face image """
    with plt.style.context(_THEME):
        fig, ax = plt.subplots(figsize=(4, 4.2), constrained_layout=True)
        plot_face(mean_face.reshape(image_shape), "Mean face", ax=ax)
    return _save(fig, path)

def plot_eigenfaces(pca, image_shape, n_components=12, path=None):
    """ Plot the leading eigenfaces from PCA with a shared diverging scale """
    with plt.style.context(_THEME):
        n = min(n_components, pca.rank_)
        cols = min(4, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows + 0.6), constrained_layout=True)
        axes = np.asarray(axes).reshape(-1)
        var_ratio = getattr(pca, "explained_variance_ratio_", None)

        for i in range(n):
            face = pca.components_[:, i].reshape(image_shape)
            vmax = float(np.max(np.abs(face))) or 1.0
            axes[i].imshow(face, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            suffix = f" ({var_ratio[i]:.1%})" if var_ratio is not None and i < len(var_ratio) else ""
            axes[i].set_title(f"PC {i + 1}{suffix}", fontsize=10, fontweight="semibold", pad=5)
            _frame_image(axes[i])
        for ax in axes[n:]:
            ax.set_visible(False)

        sm = ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r")
        cbar = fig.colorbar(sm, ax=axes[:n].tolist(), orientation="horizontal", fraction=0.045, pad=0.04, shrink=0.65)
        cbar.set_ticks([-1, 0, 1])
        cbar.set_ticklabels(["Negative (-max)", "0", "Positive (+max)"])
        fig.suptitle("Leading Eigenfaces", fontsize=13.5, fontweight="bold")
    return _save(fig, path)

def plot_variance(pca, path=None):
    """ Plot the cumulative explained variance of PCA with annotated thresholds """
    with plt.style.context(_THEME):
        cum = np.asarray(pca.cumulative_variance(), dtype=float)
        pcs = np.arange(1, len(cum) + 1)
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        ax.fill_between(pcs, cum, color="C0", alpha=0.10)
        ax.plot(pcs, cum, color="C0", lw=2.2)

        for threshold, color in zip((0.80, 0.90, 0.95), ("C2", "C1", "C3")):
            ax.axhline(threshold, ls="--", lw=1.1, color=color, alpha=0.8)
            hits = np.where(cum >= threshold)[0]
            if len(hits):
                k, v = int(pcs[hits[0]]), float(cum[hits[0]])
                ax.vlines(k, 0, v, ls=":", lw=1.1, color=color, alpha=0.75)
                ax.scatter([k], [v], color=color, edgecolor="white", lw=1.2, s=50, zorder=4,
                           label=f"{threshold:.0%} (k = {k})")
            else:
                ax.plot([], [], ls="--", color=color, label=f"{threshold:.0%}")

        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax.set(xlabel="Number of principal components", ylabel="Cumulative explained variance",
               xlim=(1, max(len(cum), 2)), ylim=(0, 1.04), title="Cumulative Explained Variance")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=True)
    return _save(fig, path)

def plot_reconstruction_grid(original, reconstructed_by_m, image_shape, path=None, sample_index=0):
    """ Plot original and reconstructed images keeping each image's original brightness """
    with plt.style.context(_THEME):
        dims = list(reconstructed_by_m)
        fig, axes = plt.subplots(1, len(dims) + 1, figsize=(2.5 * (len(dims) + 1), 3.2), constrained_layout=True)
        axes = np.atleast_1d(axes)
        orig = original[sample_index].reshape(image_shape)

        axes[0].imshow(orig, cmap="gray")
        axes[0].set_title("Original", fontweight="bold", color="C0", pad=6)
        axes[0].set_xlabel("Reference", fontsize=8.5)
        _frame_image(axes[0], color="C0", lw=1.6)

        for ax, m in zip(axes[1:], dims):
            rec = reconstructed_by_m[m][sample_index].reshape(image_shape)
            rmse = float(np.sqrt(np.mean((orig - rec) ** 2)))
            ax.imshow(rec, cmap="gray")
            ax.set_title(f"m = {m}", fontweight="semibold", pad=6)
            ax.set_xlabel(f"RMSE: {rmse:.3f}", fontsize=8.5)
            _frame_image(ax)

        fig.suptitle("PCA Image Reconstruction", fontsize=13, fontweight="bold")
    return _save(fig, path)

def plot_confusion(y_true, y_pred, labels, title, path=None):
    """ Plot a confusion matrix with counts and accuracy annotation """
    with plt.style.context(_THEME):
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        total, n = cm.sum(), len(labels)
        acc = (np.trace(cm) / total) if total else 0.0
        side = float(np.clip(0.55 * n + 2.4, 5.5, 12.5))
        fig, ax = plt.subplots(figsize=(side + 0.5, side), constrained_layout=True)

        blues = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.06, 1.0, 256)))
        im = ax.imshow(cm, cmap=blues, interpolation="nearest")
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", ls="-", lw=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

        fs = float(np.clip(10.5 - 0.13 * n, 6.5, 10))
        ax.set(xticks=range(n), yticks=range(n), xlabel="Predicted label", ylabel="True label")
        ax.set_title(f"{title}\nAccuracy: {acc:.1%} (n = {total})", fontweight="semibold", pad=10)
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=fs)
        ax.set_yticklabels(labels, fontsize=fs)

        cmap_min, cmap_max = im.cmap(0.0), im.cmap(1.0)
        cmap_max = im.cmap(1.0)
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, f"{val}", ha="center", va="center", fontsize=fs,
                    color="white" if val != 0 else cmap_max)

        fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03, shrink=0.85, label="Count")
    return _save(fig, path)


def plot_curve(frame: pd.DataFrame, x, y, title, xlabel, ylabel, path=None, hue=None):
    """ Plot a line curve from a DataFrame with optional grouping by hue """
    with plt.style.context(_THEME):
        fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
        kw = dict(marker="o", ms=6, mec="white", mew=1.1, lw=2.1)
        if hue and hue in frame:
            for key, group in frame.groupby(hue):
                ax.plot(group[x], group[y], label=str(key), **kw)
            ax.legend(title=str(hue), frameon=True)
        else:
            ax.plot(frame[x], frame[y], color="C0", **kw)
            ax.fill_between(frame[x], frame[y], color="C0", alpha=0.08)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)

def plot_pc_diagnostics(X_train, pca, image_shape, max_pcs=50, path=None):
    """ Plot correlations between PCA scores and physical proxies of the images """
    h, w = image_shape
    imgs = X_train.reshape(-1, h, w)
    proxies = {
        "mean_intensity": imgs.mean(axis=(1, 2)),
        "horizontal_gradient": np.mean(np.abs(np.diff(imgs, axis=2)), axis=(1, 2)),
        "vertical_gradient": np.mean(np.abs(np.diff(imgs, axis=1)), axis=(1, 2)),
        "border_intensity": np.mean(
            np.concatenate([imgs[:, 0, :], imgs[:, -1, :], imgs[:, :, 0], imgs[:, :, -1]], axis=1), axis=1
        ),
    }
    scores = pca.transform(X_train, min(max_pcs, pca.rank_))
    rows = [(j + 1, name, np.corrcoef(scores[:, j], vals)[0, 1])
            for j in range(scores.shape[1]) for name, vals in proxies.items()]
    frame = pd.DataFrame(rows, columns=["component", "proxy", "correlation"])

    with plt.style.context(_THEME):
        fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
        ax.axhspan(-0.1, 0.1, color="0.9", alpha=0.5, zorder=1)
        ax.axhline(0, color="0.4", lw=0.9, zorder=2)
        for name, group in frame.groupby("proxy", sort=False):
            ax.plot(group.component, group.correlation, marker="o", ms=4, mec="white", mew=0.5,
                    lw=1.8, label=name.replace("_", " ").capitalize())
        max_r = float(np.nanmax(np.abs(frame.correlation))) if len(frame) else 1.0
        ylim = min(1.05, max(0.35, max_r * 1.15))
        ax.set(xlabel="Principal component", ylabel="Pearson correlation (r)",
               xlim=(1, max(scores.shape[1], 2)), ylim=(-ylim, ylim),
               title="Physical-Proxy Correlations of PCA Scores")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
    return _save(fig, path), frame

def plot_score_pairs(scores, labels, pairs, path_dir=None):
    """ Plot scatter plots of PCA scores for specified pairs of components """
    outputs, labels = [], np.asarray(labels)
    unique = np.unique(labels)

    with plt.style.context(_THEME):
        for first, second in pairs:
            if max(first, second) >= scores.shape[1]:
                continue
            show_legend = len(unique) <= 15
            fig, ax = plt.subplots(figsize=(8.2 if show_legend else 7, 5.2), constrained_layout=True)
            ax.axhline(0, color="0.75", lw=0.9, ls="--")
            ax.axvline(0, color="0.75", lw=0.9, ls="--")
            for identity in unique:
                m = labels == identity
                ax.scatter(scores[m, first], scores[m, second], s=36, alpha=0.82,
                           edgecolors="white", linewidths=0.5, label=str(identity), zorder=3)
            ax.set(xlabel=f"PC {first + 1}", ylabel=f"PC {second + 1}",
                   title=f"PCA Score Projection: PC {first + 1} vs PC {second + 1}")
            ax.spines[["top", "right"]].set_visible(False)
            if show_legend:
                ax.legend(title="Identity", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize="small", frameon=True)
            out = Path(path_dir) / f"score_pc_{first + 1}_{second + 1}.png" if path_dir else None
            outputs.append(_save(fig, out))
    return outputs

def plot_misclassification_gallery(X_train, y_train, X_test, y_test, y_pred, pca, n_components, image_shape,
                                   max_errors=12, path=None,):
    """ Plot a gallery of misclassified test images with nearest neighbors from the training set """
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    X_test, y_test, y_pred = np.asarray(X_test), np.asarray(y_test), np.asarray(y_pred)
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same length.")
    if not (len(X_test) == len(y_test) == len(y_pred)):
        raise ValueError("X_test, y_test, and y_pred must have the same length.")
    wrong = np.flatnonzero(y_test != y_pred)
    if len(wrong) == 0 or (max_errors is not None and max_errors <= 0):
        return None, pd.DataFrame()
    k = min(n_components, getattr(pca, "rank_", n_components))
    train_scores = pca.transform(X_train, k)
    wrong_scores = pca.transform(X_test[wrong], k)

    def _nearest(score, label):
        idx = np.flatnonzero(y_train == label)
        if len(idx) == 0:
            return None, None
        dists = np.linalg.norm(train_scores[idx] - score, axis=1)
        best = int(np.argmin(dists))
        return int(idx[best]), float(dists[best])

    rows = []
    for test_idx, score in zip(wrong, wrong_scores):
        if max_errors is not None and len(rows) >= max_errors:
            break
        true_id, pred_id = y_test[test_idx], y_pred[test_idx]
        true_idx, d_true = _nearest(score, true_id)
        pred_idx, d_pred = _nearest(score, pred_id)
        if true_idx is None or pred_idx is None:
            continue
        rows.append({
            "test_index": int(test_idx),
            "true_identity": str(true_id),
            "predicted_identity": str(pred_id),
            "nearest_true_train_index": true_idx,
            "nearest_predicted_train_index": pred_idx,
            "distance_true_identity": d_true,
            "distance_predicted_identity": d_pred,
        })
    if not rows:
        return None, pd.DataFrame()
    h, w = image_shape
    tile_w = 2.4
    tile_h = float(np.clip(tile_w * (h / w), 1.8, 3.4))
    headers = (
        ("Test sample", "0.2"),
        ("Nearest true identity", "C2"),
        ("Nearest predicted identity", "C3"),
    )
    with plt.style.context(_THEME):
        fig, axes = plt.subplots(
            len(rows), 3,
            figsize=(3 * tile_w + 1.0, len(rows) * (tile_h + 0.65) + 0.85),
            squeeze=False,
            constrained_layout=True,
        )
        for col, (header, color) in enumerate(headers):
            axes[0, col].set_title(header, fontsize=10.5, fontweight="bold", color=color, pad=10)
        for r, rec in enumerate(rows):
            d_true, d_pred = rec["distance_true_identity"], rec["distance_predicted_identity"]
            panels = (
                (X_test[rec["test_index"]],
                 f"True: {rec['true_identity']}\nPred: {rec['predicted_identity']}", "0.65", 1.0),
                (X_train[rec["nearest_true_train_index"]],
                 f"{rec['true_identity']}\nd = {d_true:.2f}", "C2", 1.5),
                (X_train[rec["nearest_predicted_train_index"]],
                 f"{rec['predicted_identity']}\nd = {d_pred:.2f} (Δ {d_pred - d_true:+.2f})", "C3", 1.5),
            )
            for c, (img, caption, border, lw) in enumerate(panels):
                ax = axes[r, c]
                ax.imshow(img.reshape(image_shape), cmap="gray")
                ax.set_xlabel(caption, fontsize=8.8, labelpad=5)
                _frame_image(ax, color=border, lw=lw)

            axes[r, 0].set_ylabel(
                f"#{rec['test_index']}", rotation=0, ha="right", va="center",
                labelpad=10, fontsize=9.5, fontweight="semibold", color="0.35",
            )
        err_rate = len(wrong) / len(y_test)
        shown = f"showing {len(rows)} of {len(wrong)}" if len(rows) < len(wrong) else f"{len(wrong)} errors"
        fig.suptitle(
            f"PCA 1-NN Misclassification Analysis  (m = {k}, {shown} · {err_rate:.1%} error)",
            fontsize=12.5, fontweight="bold",
        )

    return _save(fig, path), pd.DataFrame(rows)