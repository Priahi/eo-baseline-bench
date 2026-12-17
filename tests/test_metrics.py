"""Scores and the validation threshold rule."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.metrics import (
    binary_accuracy,
    binary_f1,
    binary_iou,
    select_operating_point,
)


def test_iou_empty_masks_score_one():
    zeros = np.zeros(6, dtype=np.uint8)
    assert binary_iou(zeros, zeros) == 1.0


def test_iou_and_f1_partial_overlap():
    truth = np.array([1, 1, 0, 0])
    pred = np.array([1, 0, 1, 0])
    assert binary_iou(truth, pred) == pytest.approx(1 / 3)
    assert binary_f1(truth, pred) == pytest.approx(0.5)
    assert binary_accuracy(truth, pred) == pytest.approx(0.5)


def test_f1_empty_masks_score_one():
    zeros = np.zeros(4, dtype=np.uint8)
    assert binary_f1(zeros, zeros) == 1.0


def test_metric_shape_mismatch():
    with pytest.raises(ValueError):
        binary_iou(np.zeros(3), np.zeros(2))


def test_operating_point_recovers_a_positive_threshold():
    scores = np.array([0.0, 0.2, 0.8, 1.0])
    labels = np.array([0, 0, 1, 1])
    point = select_operating_point(scores, labels, metric="iou")
    assert point.validation_score == 1.0
    assert point.greater is True
    assert 0.2 < point.threshold <= 0.8


def test_operating_point_flips_when_the_score_is_inverted():
    scores = np.array([0.0, 0.2, 0.8, 1.0])
    labels = np.array([1, 1, 0, 0])
    point = select_operating_point(scores, labels, metric="iou")
    assert point.validation_score == 1.0
    assert point.greater is False


def test_operating_point_rejects_unknown_metric_and_empty_input():
    with pytest.raises(ValueError):
        select_operating_point(np.array([0.0]), np.array([0]), metric="kappa")
    with pytest.raises(ValueError):
        select_operating_point(np.array([]), np.array([]))
