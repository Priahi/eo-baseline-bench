"""Segmentation scores and validation operating-point selection."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

MetricName = str
MetricFn = Callable[[np.ndarray, np.ndarray], float]


def binary_iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Intersection over union. Two empty masks score 1."""

    truth, pred = _pair(y_true, y_pred)
    intersection = np.logical_and(truth, pred).sum()
    union = np.logical_or(truth, pred).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Dice / F1. Two empty masks score 1."""

    truth, pred = _pair(y_true, y_pred)
    true_positive = np.logical_and(truth, pred).sum()
    false_positive = np.logical_and(~truth, pred).sum()
    false_negative = np.logical_and(truth, ~pred).sum()
    if true_positive == 0 and false_positive == 0 and false_negative == 0:
        return 1.0
    denominator = 2 * true_positive + false_positive + false_negative
    return float((2 * true_positive) / denominator)


def binary_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of pixels that match."""

    truth, pred = _pair(y_true, y_pred)
    return float(np.mean(truth == pred))


METRICS: dict[str, MetricFn] = {
    "iou": binary_iou,
    "f1": binary_f1,
    "accuracy": binary_accuracy,
}


@dataclass(frozen=True)
class OperatingPoint:
    """A threshold rule chosen without looking at the test split."""

    threshold: float
    greater: bool
    validation_score: float


def select_operating_point(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = "iou",
) -> OperatingPoint:
    """Pick ``scores >= t`` or ``scores <= t`` to maximise ``metric`` on this batch.

    Tied thresholds use the lower median of the tied set. When both directions
    tie, the positive direction (``greater=True``) is kept. Candidates include
    an all-positive and an all-negative rule so a constant prediction is
    available when it really is best on validation.
    """

    if metric not in METRICS:
        known = ", ".join(sorted(METRICS))
        raise ValueError(f"unknown metric {metric!r}; known metrics: {known}")
    flat_scores = np.asarray(scores, dtype=np.float64).ravel()
    flat_labels = np.asarray(labels).astype(bool).ravel()
    if flat_scores.shape != flat_labels.shape:
        raise ValueError("scores and labels must have the same number of pixels")
    if flat_scores.size == 0:
        raise ValueError("cannot select a threshold on an empty batch")
    if not np.isfinite(flat_scores).all():
        raise ValueError("scores must be finite")

    score_fn = METRICS[metric]
    unique = np.unique(flat_scores)
    below = np.nextafter(unique[0], -np.inf)
    above = np.nextafter(unique[-1], np.inf)
    candidates = np.concatenate((np.array([below]), unique, np.array([above])))

    best_value = -1.0
    tied: list[tuple[bool, float]] = []
    for greater in (True, False):
        for threshold in candidates:
            if greater:
                prediction = flat_scores >= threshold
            else:
                prediction = flat_scores <= threshold
            value = score_fn(flat_labels, prediction)
            if value > best_value + 1e-12:
                best_value = value
                tied = [(greater, float(threshold))]
            elif abs(value - best_value) <= 1e-12:
                tied.append((greater, float(threshold)))

    positive = sorted(threshold for greater, threshold in tied if greater)
    negative = sorted(threshold for greater, threshold in tied if not greater)
    if positive:
        chosen = positive[(len(positive) - 1) // 2]
        return OperatingPoint(chosen, True, float(best_value))
    chosen = negative[(len(negative) - 1) // 2]
    return OperatingPoint(chosen, False, float(best_value))


def apply_operating_point(scores: np.ndarray, point: OperatingPoint) -> np.ndarray:
    """Apply a stored rule. Returns float 0/1 with the score shape."""

    values = np.asarray(scores, dtype=np.float64)
    if point.greater:
        hard = values >= point.threshold
    else:
        hard = values <= point.threshold
    return hard.astype(np.float64)


def _pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(y_true).astype(bool).ravel()
    pred = np.asarray(y_pred).astype(bool).ravel()
    if truth.shape != pred.shape:
        raise ValueError(
            f"label and prediction sizes differ: {truth.shape[0]} vs {pred.shape[0]}"
        )
    return truth, pred
