"""Band-name indices, splits, and the synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.indices import index_image, normalized_difference
from eo_baseline_bench.metrics import binary_iou
from eo_baseline_bench.tasks import (
    synthetic_change,
    synthetic_segmentation,
    synthetic_spatial,
    task_by_name,
)
from eo_baseline_bench.types import Batch


def test_local_mean_of_a_constant_matches_the_constant_and_enters_the_pixel_table():
    from eo_baseline_bench.indices import design_matrix, local_mean

    image = np.full((1, 5, 5, 1), 0.4)
    assert np.allclose(local_mean(image), 0.4)
    features = design_matrix(image, ("red",), None)
    assert features.shape == (25, 2)
    assert np.allclose(features, 0.4)


def test_group_split_keeps_each_site_in_one_split():
    from eo_baseline_bench.tasks import Task
    from eo_baseline_bench.types import TaskManifest

    images = np.zeros((6, 2, 2, 1))
    labels = np.zeros((6, 2, 2), dtype=np.uint8)
    labels[:3] = 1
    groups = ("a", "a", "b", "b", "c", "c")
    manifest = TaskManifest(
        name="sites",
        kind="segmentation",
        licence="test",
        licence_note="unit",
        bands=("gray",),
        description="grouped",
        role="dataset",
    )
    task = Task(manifest, images, labels, groups=groups)
    split = task.split(0)
    id_to_group = dict(zip(task.batch().ids, groups, strict=True))
    seen: dict[str, str] = {}
    for part, batch in (("train", split.train), ("val", split.val), ("test", split.test)):
        assert batch.n > 0
        for tile_id in batch.ids:
            group = id_to_group[tile_id]
            assert seen.setdefault(group, part) == part
    assert set(seen) == {"a", "b", "c"}


def test_ndvi_formula_and_zero_denominator():
    value = normalized_difference(np.array([0.8]), np.array([0.2]))
    assert value == pytest.approx(0.6)
    flat = normalized_difference(np.array([0.0]), np.array([0.0]))
    assert np.isfinite(flat).all()


def test_index_follows_band_names_not_channel_position():
    nir = np.full((1, 2, 2), 0.8)
    red = np.full((1, 2, 2), 0.2)
    images = np.stack((nir, red, np.zeros((1, 2, 2)), np.zeros((1, 2, 2))), axis=-1)
    named = index_image(images, ("nir", "red", "blue", "green"), "ndvi")
    assert named == pytest.approx(0.6)
    with pytest.raises(ValueError, match="nir"):
        index_image(images, ("blue", "green", "red", "swir"), "ndvi")


def test_batch_rejects_bad_labels_and_duplicate_bands():
    images = np.zeros((1, 2, 2, 1))
    with pytest.raises(ValueError):
        Batch(images, np.full((1, 2, 2), 2), ("red",), ("t0",))
    with pytest.raises(ValueError):
        Batch(np.zeros((1, 2, 2, 2)), np.zeros((1, 2, 2), dtype=np.uint8), ("red", "red"), ("t0",))


def test_split_is_a_partition_and_depends_on_the_seed():
    task = synthetic_segmentation()
    first = task.split(0)
    second = task.split(0)
    other = task.split(1)
    assert first.train.ids == second.train.ids
    assert first.test.ids != other.test.ids
    covered = set(first.train.ids) | set(first.val.ids) | set(first.test.ids)
    assert covered == set(task.batch().ids)
    assert set(first.train.ids).isdisjoint(first.val.ids)
    assert set(first.val.ids).isdisjoint(first.test.ids)
    assert first.train.n >= 1 and first.val.n >= 1 and first.test.n >= 1


def test_synthetic_manifests_are_generated_data():
    for builder in (synthetic_segmentation, synthetic_spatial, synthetic_change):
        task = builder()
        assert task.manifest.licence == "synthetic"
        assert task.manifest.role == "fixture"
        assert "third-party" in task.manifest.licence_note
        assert "not benchmark evidence" in task.manifest.licence_note
        assert task.batch().labels.min() == 0
        assert task.batch().labels.max() == 1
    change = synthetic_change()
    assert change.manifest.kind == "change"
    assert change.batch().images_t0 is not None
    assert change.batch().images_t0.shape == change.batch().images.shape


def test_segmentation_labels_match_ndvi():
    task = synthetic_segmentation()
    batch = task.batch()
    ndvi = index_image(batch.images, batch.band_names, "ndvi")
    assert np.array_equal(batch.labels, (ndvi > 0.25).astype(np.uint8))
    assert binary_iou(batch.labels, ndvi > 0.25) == 1.0


def test_unknown_task_names_the_known_ones():
    with pytest.raises(ValueError, match="synthetic-seg"):
        task_by_name("not-a-task")
