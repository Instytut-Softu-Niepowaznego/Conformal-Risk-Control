"""Klasyfikator bazowy OneVsRest(LogisticRegression) i jego diagnostyka."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier


def make_classifier() -> OneVsRestClassifier:
    """Osobna regresja logistyczna dla każdej etykiety (solver lbfgs, deterministyczny)."""
    return OneVsRestClassifier(LogisticRegression(max_iter=2000))


def fit_classifier(X: NDArray[np.float64], Y: NDArray[np.bool_]) -> OneVsRestClassifier:
    return make_classifier().fit(X, Y)


def per_label_report(
    probs: NDArray[np.float64], labels: NDArray[np.bool_], threshold: float = 0.5
) -> list[dict[str, Any]]:
    """Częstość, precyzja, czułość (recall) i F1 każdej etykiety przy stałym progu."""
    pred = probs >= threshold
    rows = []
    for k in range(labels.shape[1]):
        tp = int(np.sum(pred[:, k] & labels[:, k]))
        fp = int(np.sum(pred[:, k] & ~labels[:, k]))
        fn = int(np.sum(~pred[:, k] & labels[:, k]))
        precision = tp / (tp + fp) if tp + fp else float("nan")
        recall = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
        rows.append(
            {
                "label": k,
                "prevalence": float(labels[:, k].mean()),
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    return rows


def true_label_prob_bands(
    probs: NDArray[np.float64], labels: NDArray[np.bool_], edges: tuple[float, ...]
) -> list[dict[str, Any]]:
    """Udział prawdziwych etykiet, których p_k wpada w kolejne przedziały [a, b)."""
    p_true = probs[labels]
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        in_band = (p_true >= lo) & ((p_true < hi) if hi < 1.0 else (p_true <= hi))
        rows.append({"p_from": lo, "p_to": hi, "share_of_true_labels": float(in_band.mean())})
    return rows
