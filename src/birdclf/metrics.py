"""Metrics shared by both frameworks (numpy only, so they agree exactly)."""

from __future__ import annotations

import numpy as np


def summarize(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Accuracy, top-5 accuracy and macro-F1 from class probabilities."""
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    return {
        "accuracy": float((pred == labels).mean()),
        "top5_accuracy": float((top5 == labels[:, None]).any(1).mean()),
        "macro_f1": macro_f1(pred, labels, probs.shape[1]),
    }


def macro_f1(pred: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (labels == c))
        fp = np.sum((pred == c) & (labels != c))
        fn = np.sum((pred != c) & (labels == c))
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def top_confusions(pred: np.ndarray, labels: np.ndarray, names: list[str], k: int = 5) -> list[dict]:
    """The k most frequent (true -> predicted) mistakes."""
    pairs: dict[tuple[int, int], int] = {}
    for t, p in zip(labels.tolist(), pred.tolist(), strict=True):
        if t != p:
            pairs[(t, p)] = pairs.get((t, p), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return [{"true": names[t], "predicted": names[p], "count": n} for (t, p), n in top]
