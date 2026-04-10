"""
evaluate.py
-----------
Model evaluation: metrics computation, confusion matrices, and visualization.
Supports binary sentiment and multiclass (e.g. film) tasks.
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def _infer_average(y_true, y_pred, average: str | None) -> str:
    if average is not None:
        return average
    labels = np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()]))
    return "binary" if len(labels) == 2 else "macro"


def compute_metrics(y_true, y_pred, average: str | None = None) -> dict:
    """
    Classification metrics. For more than two classes, defaults to macro-averaged
    precision / recall / F1 (matches typical multiclass reporting).
    """
    avg = _infer_average(y_true, y_pred, average)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=avg, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
        "average": avg,
    }


def print_report(
    y_true,
    y_pred,
    model_name: str = "Model",
    target_names: list | None = None,
    labels: list | None = None,
):
    """Print a formatted classification report."""
    print(f"\n{'='*50}")
    print(f"  {model_name} — Classification Report")
    print(f"{'='*50}")
    if labels is None:
        labels = sorted(np.unique(np.concatenate([np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()])))
    if target_names is None:
        if len(labels) == 2 and set(labels) <= {0, 1}:
            target_names = ["Negative", "Positive"]
        else:
            target_names = [str(x) for x in labels]
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            zero_division=0,
        )
    )


def plot_confusion_matrices(
    results: dict,
    save_path: str | None = None,
    class_names: list | None = None,
    title: str = "Confusion Matrices",
):
    """
    Plot side-by-side confusion matrices for multiple models.

    Parameters
    ----------
    results : dict of {model_name: (y_true, y_pred)}
    class_names : tick labels (rows/cols); if None, inferred for binary or numeric labels
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 6), 4.8))
    if n == 1:
        axes = [axes]

    for ax, (name, (y_true, y_pred)) in zip(axes, results.items()):
        y_true = np.asarray(y_true)
        y_pred = np.asarray(y_pred)
        labels = sorted(np.unique(np.concatenate([y_true.ravel(), y_pred.ravel()])))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        tick_names = class_names if class_names is not None else [str(x) for x in labels]
        if len(tick_names) != cm.shape[0]:
            tick_names = [str(x) for x in labels]

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=tick_names,
            yticklabels=tick_names,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name}")

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved confusion matrices to {save_path}")
    plt.close(fig)


def plot_metrics_comparison(
    metrics_dict: dict,
    save_path: str | None = None,
    chart_title: str = "Model Comparison",
):
    """
    Bar chart comparing models across accuracy, precision, recall, F1.
    """
    models = list(metrics_dict.keys())
    metric_names = ["accuracy", "precision", "recall", "f1"]

    x = np.arange(len(metric_names))
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(max(8, 2 + 2 * len(models)), 5))
    for i, model in enumerate(models):
        values = [metrics_dict[model][m] for m in metric_names]
        bars = ax.bar(x + i * width, values, width, label=model, alpha=0.85)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels([m.capitalize() for m in metric_names])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(chart_title, fontweight="bold")
    ax.legend()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved metrics comparison to {save_path}")
    plt.close(fig)


def plot_top_features(features_dict: dict, model_name: str, save_path: str | None = None):
    """
    Horizontal bar charts for binary sentiment: keys ``positive`` / ``negative``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (label, items) in zip(axes, features_dict.items()):
        words = [w for w, _ in items[:10]]
        weights = [w for _, w in items[:10]]
        color = "#2196F3" if label == "positive" else "#F44336"
        ax.barh(words[::-1], [abs(w) for w in weights[::-1]], color=color, alpha=0.8)
        ax.set_xlabel("Coefficient magnitude")
        ax.set_title(f"Top {str(label).capitalize()} Features")

    plt.suptitle(f"{model_name} — Most Predictive Words", fontsize=13, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved feature importance to {save_path}")
    plt.close(fig)


def plot_top_features_multiclass(
    features_by_class: dict,
    model_name: str,
    save_path: str | None = None,
    max_classes_per_figure: int = 4,
    top_k: int = 10,
):
    """
    One horizontal bar subplot per class: ``features_by_class[class_name]`` = list of (word, weight).
    Long class lists are split across multiple saved figures if needed (suffix _partN).
    """
    class_items = list(features_by_class.items())
    n_classes = len(class_items)
    if n_classes == 0:
        return

    def draw_chunk(chunk, fig_index: int):
        n = len(chunk)
        ncols = min(2, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.2 * nrows))
        if nrows * ncols == 1:
            axes = np.array([axes])
        axes = axes.ravel()

        colors = [
            "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
            "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
        ]
        for ax, (class_name, items), idx in zip(axes, chunk, range(n)):
            items = items[:top_k]
            words = [w for w, _ in items]
            weights = [float(w) for _, w in items]
            color = colors[idx % len(colors)]
            ax.barh(words[::-1], [abs(w) for w in weights[::-1]], color=color, alpha=0.85)
            ax.set_xlabel("|Coefficient|")
            ax.set_title(str(class_name), fontsize=11)

        for j in range(len(chunk), len(axes)):
            axes[j].set_visible(False)

        plt.suptitle(f"{model_name} — Top features per class", fontsize=13, fontweight="bold")
        plt.tight_layout()

        out = save_path
        if out and n_classes > max_classes_per_figure:
            base, ext = os.path.splitext(save_path)
            out = f"{base}_part{fig_index}{ext or '.png'}"

        if out:
            fig.savefig(out, dpi=150, bbox_inches="tight")
            print(f"Saved multiclass feature plot to {out}")
        plt.close(fig)

    for start in range(0, n_classes, max_classes_per_figure):
        chunk = class_items[start : start + max_classes_per_figure]
        draw_chunk(chunk, start // max_classes_per_figure)


def plot_coefficient_heatmap(
    model,
    vectorizer,
    class_names: list,
    save_path: str | None = None,
    top_k: int = 25,
):
    """
    Heatmap of linear model coefficients for the union of top-|coef| features per class.
    """
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = np.atleast_2d(np.asarray(model.coef_))
    if coefs.shape[0] != len(class_names):
        raise ValueError("class_names length must match number of rows in model.coef_.")

    selected = set()
    for row in coefs:
        idx = np.argsort(np.abs(row))[-top_k:]
        selected.update(idx.tolist())
    idx_sorted = sorted(selected)
    if not idx_sorted:
        return

    sub = coefs[:, idx_sorted]
    words = [feature_names[i] for i in idx_sorted]

    fig, ax = plt.subplots(figsize=(max(10, len(words) * 0.35), max(4, len(class_names) * 0.5)))
    im = ax.imshow(sub, aspect="auto", cmap="RdBu_r", vmin=-np.max(np.abs(sub)), vmax=np.max(np.abs(sub)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels([str(c) for c in class_names], fontsize=9)
    ax.set_xticks(np.arange(len(words)))
    ax.set_xticklabels(words, rotation=75, ha="right", fontsize=8)
    ax.set_title("Coefficient heatmap (top features per class)", fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved coefficient heatmap to {save_path}")
    plt.close(fig)
