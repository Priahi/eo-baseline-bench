"""Classical baselines and the callable model arm."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.arms import (
    CallableArm,
    ConstantArm,
    EncoderTrainModeError,
    LogisticArm,
    PersistenceArm,
    RandomForestArm,
    RidgeArm,
    SpectralIndexArm,
)
from eo_baseline_bench.catalog import make_arm
from eo_baseline_bench.metrics import binary_iou
from eo_baseline_bench.models import EmbeddingAdapter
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


def test_logistic_and_ridge_recover_the_ndvi_rule_on_held_out_tiles():
    task = synthetic_segmentation()
    split = task.split(0)
    for arm in (LogisticArm(), RidgeArm()):
        arm.fit(split.train, seed=0)
        arm.select(split.val)
        score = binary_iou(split.test.labels, arm.predict(split.test))
        assert score > 0.9
        again = type(arm)()
        again.fit(split.train, seed=0)
        again.select(split.val)
        assert np.allclose(arm.predict_scores(split.test), again.predict_scores(split.test))


def test_embedding_adapter_requires_an_encoder_and_fits_the_supplied_map():
    with pytest.raises(TypeError):
        EmbeddingAdapter(None)  # type: ignore[arg-type]

    def encoder(images: np.ndarray) -> np.ndarray:
        nir = images[..., 3]
        red = images[..., 2]
        ndvi = (nir - red) / np.maximum(nir + red, 1e-8)
        return ndvi[..., None]

    task = synthetic_segmentation()
    split = task.split(0)
    arm = EmbeddingAdapter(encoder, name="ndvi-map")
    arm.fit(split.train, seed=0)
    arm.select(split.val)
    assert binary_iou(split.test.labels, arm.predict(split.test)) > 0.95
    assert arm.implementation == "embedding-adapter"


def test_embedding_adapter_refuses_train_mode():
    class Stuck:
        def __init__(self) -> None:
            self.training = True

        def eval(self) -> None:
            return None

    def encoder(images: np.ndarray) -> np.ndarray:
        return images[..., :1]

    arm = EmbeddingAdapter(encoder, module=Stuck(), name="stuck")
    batch = synthetic_segmentation().batch()
    with pytest.raises(EncoderTrainModeError, match="train mode"):
        arm.fit(batch, seed=0)


def test_packaged_names_do_not_build_a_fake_foundation_model():
    with pytest.raises(ValueError, match="unknown arm"):
        make_arm("foundation")
    logistic = make_arm("logistic")
    assert logistic.implementation == "pixel-logistic"
    assert make_arm("ridge").implementation == "pixel-ridge"


def test_callable_arm_refuses_train_mode_and_only_fits_on_the_batch_it_is_given():
    seen: dict = {}

    class StuckModule:
        def __init__(self):
            self.training = True

        def eval(self):
            return None

    def fit_fn(batch, seed):
        seen["ids"] = batch.ids
        seen["seed"] = seed

    hook = CallableArm(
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

    healthy = CallableArm(
        score_fn=lambda batch: batch.images[..., 3],
        module=HealthyModule(),
        name="healthy",
    )
    healthy.fit(batch, seed=0)
    healthy.select(batch)
    assert healthy.predict(batch).shape == batch.labels.shape
