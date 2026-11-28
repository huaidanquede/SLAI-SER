"""Standard classification metrics and confusion-matrix exports."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, hamming_loss,
    multilabel_confusion_matrix, precision_recall_fscore_support,
)


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], labels: Sequence[str]) -> dict:
    if np.asarray(y_true).ndim == 2:
        true_matrix = np.asarray(y_true, dtype=int)
        pred_matrix = np.asarray(y_pred, dtype=int)
        precision, recall, f1, support = precision_recall_fscore_support(
            true_matrix, pred_matrix, zero_division=0, average=None
        )
        exact_accuracy = float(np.all(true_matrix == pred_matrix, axis=1).mean()) if len(true_matrix) else 0.0
        present_classes = true_matrix.sum(axis=0) > 0
        weighted_accuracy = float(np.average(recall, weights=support)) if support.sum() else 0.0
        return {
            "WAF": float(np.average(f1, weights=support)) if support.sum() else 0.0,
            "WA": weighted_accuracy,
            "Subset-Accuracy": exact_accuracy,
            "UA": float(recall[present_classes].mean()) if present_classes.any() else 0.0,
            "Macro-F1": float(f1[present_classes].mean()) if present_classes.any() else 0.0,
            "Macro-F1-All-Classes": float(f1.mean()) if len(f1) else 0.0,
            "Micro-F1": float(f1_score(true_matrix, pred_matrix, average="micro", zero_division=0)),
            "Hamming-Loss": float(hamming_loss(true_matrix, pred_matrix)),
            "metric_definitions": {
                "WA": "support-weighted class recall (micro recall)",
                "UA": "mean class recall over classes with positive test support",
                "Subset-Accuracy": "fraction of utterances whose complete in-vocabulary label sets match",
                "Macro-F1": "mean F1 over classes with positive test support",
            },
            "per_class": [{"label": labels[i], "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])} for i in range(len(labels))],
            "confusion_matrix": multilabel_confusion_matrix(true_matrix, pred_matrix),
        }
    ids = np.arange(len(labels))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    class_recall = np.divide(cm.diagonal(), cm.sum(axis=1), out=np.zeros(len(labels), dtype=float), where=cm.sum(axis=1) != 0)
    accuracy = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    weighted_f1 = float(np.average(f1, weights=support)) if support.sum() else 0.0
    present_classes = cm.sum(axis=1) > 0
    return {
        "WAF": weighted_f1,
        "WA": accuracy,
        "UA": float(class_recall[present_classes].mean()) if present_classes.any() else 0.0,
        "Macro-F1": float(f1.mean()) if len(f1) else 0.0,
        "per_class": [
            {"label": labels[i], "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i in range(len(labels))
        ],
        "confusion_matrix": cm,
    }


def _draw_confusion_matrix(cm: np.ndarray, labels: Sequence[str], ax, colorbar: bool) -> None:
    totals = cm.sum(axis=1, keepdims=True)
    recall_pct = np.divide(cm, totals, out=np.zeros_like(cm, dtype=float), where=totals != 0) * 100
    annotations = np.empty(cm.shape, dtype=object)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            annotations[row, col] = f"{recall_pct[row, col]:.1f}%\n(n={cm[row, col]})"
    sns.heatmap(recall_pct, annot=annotations, fmt="", cmap="Blues", xticklabels=labels, yticklabels=labels,
                vmin=0, vmax=100, cbar=colorbar, cbar_kws={"label": "Share of true row (%)"}, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")


def save_confusion_matrix(cm: np.ndarray, labels: Sequence[str], png_path: str | Path, csv_path: str | Path) -> None:
    Path(png_path).parent.mkdir(parents=True, exist_ok=True)
    if cm.ndim == 3:
        support = cm[:, 1, 0] + cm[:, 1, 1]
        display_indices = np.argsort(-support)[:min(36, len(labels))]
        display_count = len(display_indices)
        columns = min(3, display_count)
        rows = (display_count + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(3.2 * columns, 3 * rows))
        for ax, index in zip(axes.flat, display_indices):
            label, matrix = labels[index], cm[index]
            _draw_confusion_matrix(matrix, ("Absent", "Present"), ax, colorbar=False)
            ax.set_title(f"{label} (support={support[index]})")
        for ax in list(axes.flat)[display_count:]:
            ax.set_axis_off()
        fig.suptitle(
            f"One-vs-rest confusion matrices · top {display_count} classes by support",
            y=0.998,
            fontsize=15,
        )
        pd.DataFrame(cm.reshape(-1, 4), index=labels, columns=["TN", "FP", "FN", "TP"]).to_csv(csv_path, index_label="label")
    else:
        fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), max(6, len(labels) * 0.9)))
        _draw_confusion_matrix(cm, labels, ax, colorbar=True)
        ax.set_title("Confusion matrix (row percentages and counts)")
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(csv_path, index_label="true_label")
    if cm.ndim == 3:
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985))
    else:
        fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
