"""Degenerate-output checks for model arms.

A model collapses when, on a mixed class prior, its hard map is a single
class, or (for arms that emit probabilities) the probability image has almost
no range or is both low-entropy and far from the class prior. Constant
baselines are not models: the runner marks them exempt so an all-negative
rule is a baseline, not a failed fit.

The same check runs on each batch and on the whole validation epoch. With the
default ``batch_fail_fraction`` of 1, a single odd batch does not fail an
otherwise healthy epoch; the epoch check still fails a constant validation map.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class CollapseError(RuntimeError):
    """Raised when a model arm's predictions are degenerate and the run is strict."""


@dataclass(frozen=True)
class CollapseConfig:
    """Thresholds for the degenerate-output check. All of them are relative, not site-specific."""

    prior_low: float = 0.05
    prior_high: float = 0.95
    min_entropy_bits: float = 0.05
    max_rate_gap: float = 0.25
    min_probability_range: float = 0.05
    batch_fail_fraction: float = 1.0


@dataclass(frozen=True)
class GuardReport:
    """One arm on one validation split."""

    collapsed: bool
    reason: str
    entropy: float
    positive_rate: float
    class_prior: float
    n_batches: int
    n_collapsed_batches: int


class CollapseGuard:
    """Per-batch and per-epoch collapse check."""

    def __init__(self, config: CollapseConfig | None = None, batch_size: int = 4) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.config = config if config is not None else CollapseConfig()
        self.batch_size = batch_size

    def assess(
        self,
        hard: np.ndarray,
        soft: np.ndarray,
        labels: np.ndarray,
        *,
        scores_are_probabilities: bool,
    ) -> GuardReport:
        """Assess a validation epoch and its batches.

        ``hard`` and ``soft`` and ``labels`` share shape ``(N, H, W)`` or any
        shape that agrees elementwise. Batching is along axis 0.
        """

        hard_arr = np.asarray(hard, dtype=np.float64)
        soft_arr = np.asarray(soft, dtype=np.float64)
        label_arr = np.asarray(labels).astype(bool)
        if hard_arr.shape != label_arr.shape or soft_arr.shape != label_arr.shape:
            raise ValueError("hard predictions, probabilities, and labels must share a shape")
        if hard_arr.ndim == 0 or hard_arr.shape[0] == 0:
            raise ValueError("collapse check needs at least one tile")

        batch_flags: list[bool] = []
        entropies: list[float] = []
        for start in range(0, hard_arr.shape[0], self.batch_size):
            stop = start + self.batch_size
            flag, _reason, entropy, _rate, _prior = _assess_map(
                hard_arr[start:stop],
                soft_arr[start:stop],
                label_arr[start:stop],
                self.config,
                scores_are_probabilities,
            )
            batch_flags.append(flag)
            entropies.append(entropy)

        epoch_flag, epoch_reason, entropy, rate, prior = _assess_map(
            hard_arr,
            soft_arr,
            label_arr,
            self.config,
            scores_are_probabilities,
        )
        n_batches = len(batch_flags)
        n_collapsed = int(sum(batch_flags))
        fraction = n_collapsed / n_batches if n_batches else 0.0
        batch_fail = n_batches > 0 and fraction + 1e-12 >= self.config.batch_fail_fraction
        collapsed = bool(epoch_flag or batch_fail)
        if epoch_flag:
            reason = epoch_reason
        elif batch_fail:
            reason = f"{n_collapsed}/{n_batches} batches collapsed"
        else:
            reason = ""
        reported_entropy = float(np.mean(entropies)) if entropies else entropy
        return GuardReport(
            collapsed=collapsed,
            reason=reason,
            entropy=reported_entropy,
            positive_rate=rate,
            class_prior=prior,
            n_batches=n_batches,
            n_collapsed_batches=n_collapsed,
        )


def _assess_map(
    hard: np.ndarray,
    soft: np.ndarray,
    labels: np.ndarray,
    config: CollapseConfig,
    scores_are_probabilities: bool,
) -> tuple[bool, str, float, float, float]:
    flat_hard = np.asarray(hard, dtype=np.float64).ravel()
    flat_soft = np.asarray(soft, dtype=np.float64).ravel()
    flat_labels = np.asarray(labels).astype(bool).ravel()
    prior = float(flat_labels.mean()) if flat_labels.size else 0.0
    if flat_hard.size == 0:
        return False, "", 0.0, 0.0, prior
    if not np.isfinite(flat_hard).all() or not np.isfinite(flat_soft).all():
        return True, "non-finite predictions", 0.0, 0.0, prior

    rate = float(np.mean(flat_hard >= 0.5))
    entropy = _pixel_entropy(flat_soft)
    mixed = config.prior_low <= prior <= config.prior_high
    constant_hard = int(np.unique(np.round(flat_hard, decimals=6)).size) <= 1
    if mixed and (constant_hard or rate == 0.0 or rate == 1.0):
        return True, "constant hard prediction on a mixed class prior", entropy, rate, prior
    if scores_are_probabilities and mixed:
        span = float(flat_soft.max() - flat_soft.min())
        if span < config.min_probability_range:
            return True, "probability range collapsed on a mixed class prior", entropy, rate, prior
        if entropy < config.min_entropy_bits and abs(float(flat_soft.mean()) - prior) > config.max_rate_gap:
            return (
                True,
                "low entropy and positive rate far from the class prior",
                entropy,
                rate,
                prior,
            )
    return False, "", entropy, rate, prior


def _pixel_entropy(probability: np.ndarray) -> float:
    """Mean binary entropy in bits. Hard 0/1 pixels contribute 0."""

    values = np.clip(np.asarray(probability, dtype=np.float64), 0.0, 1.0)
    entropy = np.zeros(values.shape, dtype=np.float64)
    middle = (values > 0.0) & (values < 1.0)
    if np.any(middle):
        kept = values[middle]
        entropy[middle] = -(kept * np.log2(kept) + (1.0 - kept) * np.log2(1.0 - kept))
    return float(entropy.mean()) if entropy.size else 0.0
