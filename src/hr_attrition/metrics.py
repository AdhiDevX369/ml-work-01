from __future__ import annotations

import numpy as np


def balance_report(y: np.ndarray) -> dict:
    """Prove the class imbalance and why accuracy hides it.

    A model that always says No gets high accuracy and zero F1 on leavers.
    """
    y = np.asarray(y, dtype=np.int8)
    n_yes = int(y.sum())
    n = int(y.size)
    n_no = n - n_yes
    if n == 0 or n_yes == 0 or n_no == 0:
        raise ValueError("Both classes are required")
    return {
        "rows": n,
        "n_yes": n_yes,
        "n_no": n_no,
        "yes_rate": n_yes / n,
        "no_per_yes": n_no / n_yes,
        "majority_accuracy": n_no / n,
        "majority_positive_f1": 0.0,
    }


def _f1(precision: float, recall: float) -> float:
    total = precision + recall
    if total == 0:
        return 0.0
    return 2.0 * precision * recall / total


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> dict:
    """Positive-class F1 sweep. Sort once, then one pass over tied scores.

    Predict Yes when score >= threshold. Complexity is O(n log n).
    """
    labels = np.asarray(y, dtype=np.int8)
    values = np.asarray(scores, dtype=np.float64)
    if labels.shape != values.shape:
        raise ValueError("y and scores must have the same shape")
    positives = int(labels.sum())
    negatives = int(labels.size - positives)
    if positives == 0:
        raise ValueError("No positive labels")

    order = np.argsort(-values, kind="mergesort")
    labels = labels[order]
    values = values[order]

    true_positive = 0
    false_positive = 0
    best = {
        "threshold": float(values[0]) + 1.0,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "tp": 0,
        "fp": 0,
        "fn": positives,
        "tn": negatives,
    }
    start = 0
    n = labels.size
    while start < n:
        stop = start + 1
        while stop < n and values[stop] == values[start]:
            stop += 1
        chunk = labels[start:stop]
        added = int(chunk.sum())
        true_positive += added
        false_positive += (stop - start) - added
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / positives
        score = _f1(precision, recall)
        if score > best["f1"]:
            best = {
                "threshold": float(values[start]),
                "f1": float(score),
                "precision": float(precision),
                "recall": float(recall),
                "tp": true_positive,
                "fp": false_positive,
                "fn": positives - true_positive,
                "tn": negatives - false_positive,
            }
        start = stop
    return best


def confusion_at(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(y, dtype=np.int8)
    predicted = np.asarray(scores) >= threshold
    true_positive = int(np.count_nonzero(predicted & (labels == 1)))
    false_positive = int(np.count_nonzero(predicted & (labels == 0)))
    false_negative = int(np.count_nonzero(~predicted & (labels == 1)))
    true_negative = int(np.count_nonzero(~predicted & (labels == 0)))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "threshold": float(threshold),
        "f1": _f1(precision, recall),
        "precision": float(precision),
        "recall": float(recall),
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "tn": true_negative,
    }
