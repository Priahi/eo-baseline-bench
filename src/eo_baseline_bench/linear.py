"""Ridge and L2 logistic regression on pixel rows.

Both solvers standardize columns, append an intercept, and leave the
intercept unpenalized. Callers choose the validation threshold separately.
"""

from __future__ import annotations

import math

import numpy as np


def subsample_rows(
    features: np.ndarray,
    targets: np.ndarray,
    max_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return at most ``max_rows`` paired rows, drawn without replacement."""

    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    if features.shape[0] != targets.shape[0]:
        raise ValueError("features and targets must have the same number of rows")
    if features.shape[0] <= max_rows:
        return features, targets
    rng = np.random.default_rng(seed)
    keep = rng.choice(features.shape[0], size=max_rows, replace=False)
    return features[keep], targets[keep]


def fit_ridge(
    features: np.ndarray,
    targets: np.ndarray,
    l2: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a linear model. Returns ``(mean, std, coefficients)`` with intercept last."""

    if l2 < 0.0:
        raise ValueError("l2 must be >= 0")
    scaled, mu, sd, design = _design(features)
    del scaled
    penalty = np.eye(design.shape[1]) * l2
    penalty[-1, -1] = 0.0
    gram = design.T @ design + penalty
    coef = np.linalg.lstsq(gram, design.T @ targets.astype(np.float64), rcond=None)[0]
    return mu, sd, coef


def predict_ridge(
    features: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    """Apply a ridge fit. The result is an unbounded score per row."""

    _scaled, _mu, _sd, design = _design(features, mu, sd)
    return design @ coef


def fit_logistic(
    features: np.ndarray,
    targets: np.ndarray,
    l2: float = 1.0,
    max_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit an L2 logistic model by Newton steps. Returns ``(mean, std, coefficients)``."""

    if l2 < 0.0:
        raise ValueError("l2 must be >= 0")
    if max_iter < 1:
        raise ValueError("max_iter must be positive")
    if features.shape[0] == 0:
        raise ValueError("logistic regression needs at least one row")
    _scaled, mu, sd, design = _design(features)
    y = targets.astype(np.float64)
    if float(np.min(y)) == float(np.max(y)):
        prob = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
        coef = np.zeros(design.shape[1], dtype=np.float64)
        coef[-1] = math.log(prob / (1.0 - prob))
        return mu, sd, coef
    coef = np.zeros(design.shape[1], dtype=np.float64)
    penalty = np.eye(design.shape[1]) * l2
    penalty[-1, -1] = 0.0
    for _step in range(max_iter):
        logits = np.clip(design @ coef, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        weight = np.maximum(prob * (1.0 - prob), 1e-6)
        grad = design.T @ (prob - y) + penalty @ coef
        hessian = (design.T * weight) @ design + penalty
        try:
            delta = np.linalg.solve(hessian, grad)
        except np.linalg.LinAlgError:
            delta = np.linalg.lstsq(hessian, grad, rcond=None)[0]
        coef = coef - delta
        if float(np.max(np.abs(delta))) < 1e-6:
            break
    return mu, sd, coef


def predict_logistic(
    features: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    coef: np.ndarray,
) -> np.ndarray:
    """Apply a logistic fit. The result is a probability per row."""

    _scaled, _mu, _sd, design = _design(features, mu, sd)
    logits = np.clip(design @ coef, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _design(
    features: np.ndarray,
    mu: np.ndarray | None = None,
    sd: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("features must have shape (rows, columns) with at least one column")
    if not np.isfinite(values).all():
        raise ValueError("features must be finite")
    if mu is None:
        center = values.mean(axis=0)
    else:
        center = np.asarray(mu, dtype=np.float64)
    if sd is None:
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
    else:
        scale = np.asarray(sd, dtype=np.float64)
    scaled = (values - center) / scale
    design = np.concatenate((scaled, np.ones((scaled.shape[0], 1), dtype=np.float64)), axis=1)
    return scaled, center, scale, design
