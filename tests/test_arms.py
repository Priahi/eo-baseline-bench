"""Baselines, the spatial hook, and the frozen-encoder adapter."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.arms import (
    ConstantArm,
    EncoderTrainModeError,
    FoundationAdapter,
    FrozenEncoder,
    PersistenceArm,
    RandomForestArm,
    ReferenceSpatialHook,
    SpectralIndexArm,
    UNetHook,
    _conv_same,
)
from eo_baseline_bench.metrics import binary_iou
from eo_baseline_bench.tasks import synthetic_change, synthetic_segmentation
from eo_baseline_bench.types import Batch


def _quad_batch(pixels: list[tuple[float, float, int]]) -> Batch:
    """One tile of 1 x N pixels. Each pixel is (nir, red, label)."""

    width = len(pixels)
    images = np.zeros((1, 1, width, 4), dtype=np.float64)
    labels = np.zeros((1, 1, width), dtype=np.uint8)
    for index, (nir, red, label) in enumerate(pixels):
        images[0, 0, index, 0] = 0.05
        images[0, 0, index, 1] = 0.10
        images[0, 0, index, 2] = red
        images[0, 0, index, 3] = nir
        labels[0, 0, index] = label
    return Batch(images, labels, ("blue", "green", "red", "nir"), ("tile",))


def test_constant_and_persistence_ignore_validation():
    batch = _quad_batch([(0.8, 0.2, 1), (0.2, 0.6, 0)])
    negative = ConstantArm(0.0, "all-negative")
    negative.select(batch)
    assert np.all(negative.predict(batch) == 0.0)
    positive = ConstantArm(1.0, "all-positive")
    assert np.all(positive.predict(batch) == 1.0)
    persistence = PersistenceArm()
    assert persistence.kind == "baseline"
    assert np.all(persistence.predict(batch) == 0.0)


def test_spectral_index_separates_its_own_rule_and_ignores_test_labels():
    task = synthetic_segmentation()
    batch = task.batch()
    arm = SpectralIndexArm()
    arm.fit(batch, seed=0)
    arm.select(batch)
    assert arm.chosen_index == "ndvi"
    assert binary_iou(batch.labels, arm.predict(batch)) == 1.0
    held = (arm.operating_point.threshold, arm.operating_point.greater, arm.chosen_index)
    batch.labels[:] = 1 - batch.labels
    arm.predict(batch)
    assert (arm.operating_point.threshold, arm.operating_point.greater, arm.chosen_index) == held


def test_named_index_requires_its_bands():
    images = np.zeros((1, 2, 2, 2))
    batch = Batch(images, np.zeros((1, 2, 2), dtype=np.uint8), ("blue", "green"), ("t",))
    arm = SpectralIndexArm(index="ndvi")
    with pytest.raises(ValueError, match="nir"):
        arm.select(batch)


def test_change_index_beats_persistence_in_sample():
    task = synthetic_change()
    batch = task.batch()
    index = SpectralIndexArm()
    index.fit(batch, seed=0)
    index.select(batch)
    persistence = PersistenceArm()
    persistence.select(batch)
    assert binary_iou(batch.labels, index.predict(batch)) == 1.0
    assert binary_iou(batch.labels, persistence.predict(batch)) == 0.0


def test_forest_is_deterministic_and_in_unit_interval():
    task = synthetic_segmentation()
    split = task.split(0)
    arm = RandomForestArm(n_estimators=3, max_depth=4)
    arm.fit(split.train, seed=7)
    arm.select(split.val)
    first = arm.predict_proba(split.test)
    again = RandomForestArm(n_estimators=3, max_depth=4)
    again.fit(split.train, seed=7)
    again.select(split.val)
    second = again.predict_proba(split.test)
    assert first.shape == split.test.labels.shape
    assert np.all((first >= 0.0) & (first <= 1.0))
    assert np.array_equal(first, second)
    assert binary_iou(split.test.labels, arm.predict(split.test)) > binary_iou(
        split.test.labels, np.zeros_like(first)
    )


def test_predict_before_select_is_refused():
    task = synthetic_segmentation()
    arm = SpectralIndexArm()
    with pytest.raises(RuntimeError):
        arm.predict(task.batch())


def test_convolution_laplacian_on_a_constant_and_a_spike():
    constant = np.ones((1, 5, 5, 1))
    kernel = np.zeros((1, 3, 3, 1))
    kernel[0, :, :, 0] = -1.0
    kernel[0, 1, 1, 0] = 8.0
    assert np.allclose(_conv_same(constant, kernel), 0.0)
    spike = np.zeros((1, 5, 5, 1))
    spike[0, 2, 2, 0] = 1.0
    response = _conv_same(spike, kernel)
    assert response[0, 2, 2, 0] == pytest.approx(8.0)
    assert response[0, 2, 1, 0] == pytest.approx(-1.0)


def test_spatial_hook_keeps_frozen_filters_across_resets():
    task = synthetic_segmentation()
    arm = ReferenceSpatialHook(n_filters=2, encoder_seed=3)
    first = task.split(0)
    second = task.split(1)
    arm.fit(first.train, seed=0)
    held = arm.kernels.copy()
    arm.reset()
    arm.fit(second.train, seed=1)
    assert np.array_equal(arm.kernels, held)
    assert arm.predict_scores(second.test).shape == second.test.labels.shape


def test_foundation_encoder_weights_do_not_change_between_seeds():
    task = synthetic_segmentation()
    arm = FoundationAdapter(embed_dim=4, encoder_seed=11)
    first = task.split(0)
    second = task.split(1)
    arm.fit(first.train, seed=0)
    held = np.array(arm.encoder.weight, copy=True)
    arm.reset()
    arm.fit(second.train, seed=1)
    assert np.array_equal(arm.encoder.weight, held)


def test_foundation_refuses_an_encoder_left_in_train_mode():
    class StuckEncoder(FrozenEncoder):
        def eval(self):
            return self

    encoder = StuckEncoder(4, 3, seed=0)
    encoder.train(True)
    arm = FoundationAdapter(encoder=encoder)
    batch = synthetic_segmentation().batch()
    with pytest.raises(EncoderTrainModeError, match="train mode"):
        arm.fit(batch, seed=0)


def test_unet_hook_refuses_train_mode_and_only_fits_on_the_batch_it_is_given():
    seen: dict = {}

    class StuckModule:
        def __init__(self):
            self.training = True

        def eval(self):
            return None

    def fit_fn(batch, seed):
        seen["ids"] = batch.ids
        seen["seed"] = seed

    hook = UNetHook(
        score_fn=lambda batch: np.zeros(batch.labels.shape),
        fit_fn=fit_fn,
        module=StuckModule(),
        name="hook",
    )
    batch = synthetic_segmentation().batch()
    with pytest.raises(EncoderTrainModeError):
        hook.fit(batch, seed=4)
        hook.select(batch)
    assert seen["seed"] == 4
    assert seen["ids"] == batch.ids

    class HealthyModule:
        def __init__(self):
            self.training = True

        def eval(self):
            self.training = False

    healthy = UNetHook(
        score_fn=lambda batch: batch.images[..., 3],
        module=HealthyModule(),
        name="healthy",
    )
    healthy.fit(batch, seed=0)
    healthy.select(batch)
    assert healthy.predict(batch).shape == batch.labels.shape
