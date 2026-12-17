"""Collapse detection on constant maps, probability collapse, and batches."""

from __future__ import annotations

import numpy as np

from eo_baseline_bench.guard import CollapseConfig, CollapseGuard


def _maps(hard_value, soft_value, prior_fraction=0.4, tiles=4, size=8):
    labels = np.zeros((tiles, size, size), dtype=np.uint8)
    cut = int(size * size * prior_fraction)
    flat = labels.reshape(tiles, -1)
    flat[:, :cut] = 1
    hard = np.full_like(labels, hard_value, dtype=np.float64)
    soft = np.full_like(labels, soft_value, dtype=np.float64)
    return hard, soft, labels


def test_constant_hard_map_on_a_mixed_prior_collapses():
    guard = CollapseGuard(batch_size=2)
    hard, soft, labels = _maps(0.0, 0.0)
    report = guard.assess(hard, soft, labels, scores_are_probabilities=False)
    assert report.collapsed is True
    assert "constant" in report.reason
    assert report.n_batches == 2
    assert report.n_collapsed_batches == 2


def test_mixed_hard_map_does_not_collapse():
    guard = CollapseGuard()
    hard, soft, labels = _maps(0.0, 0.0)
    hard = labels.astype(np.float64)
    soft = hard.copy()
    report = guard.assess(hard, soft, labels, scores_are_probabilities=False)
    assert report.collapsed is False
    assert report.reason == ""


def test_narrow_probability_range_collapses():
    guard = CollapseGuard(CollapseConfig(min_probability_range=0.05))
    _hard, _soft, labels = _maps(0.0, 0.5)
    hard = labels.astype(np.float64)
    soft = np.full(labels.shape, 0.5)
    soft[..., 0] = 0.51
    report = guard.assess(hard, soft, labels, scores_are_probabilities=True)
    assert report.collapsed is True
    assert "range" in report.reason


def test_non_finite_predictions_collapse():
    guard = CollapseGuard()
    hard, soft, labels = _maps(1.0, 1.0)
    soft = soft.copy()
    soft[0, 0, 0] = np.nan
    report = guard.assess(hard, soft, labels, scores_are_probabilities=True)
    assert report.collapsed is True
    assert "non-finite" in report.reason


def test_batch_fraction_can_fail_without_an_epoch_collapse():
    guard = CollapseGuard(CollapseConfig(batch_fail_fraction=0.5), batch_size=1)
    labels = np.zeros((2, 4, 4), dtype=np.uint8)
    labels[:, :, :2] = 1
    hard = labels.astype(np.float64)
    hard[0] = 0.0
    report = guard.assess(hard, hard, labels, scores_are_probabilities=False)
    assert report.n_collapsed_batches == 1
    assert report.collapsed is True
    assert report.reason.startswith("1/2")
