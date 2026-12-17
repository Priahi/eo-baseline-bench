"""Tasks and deterministic synthetic fixtures.

The fixtures are generated in this package. They are not a slice of a
satellite archive. Labels on ``synthetic-seg`` are an NDVI threshold, labels
on ``synthetic-spatial`` are the sign of a Laplacian, and labels on
``synthetic-change`` are a threshold on the absolute NDVI change. Those
rules are the ground truth of the fixture, so a baseline that implements the
same rule can be checked exactly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from eo_baseline_bench.indices import index_image
from eo_baseline_bench.types import Batch, Split, TaskManifest

TaskBuilder = Callable[[], "Task"]

_BANDS = ("blue", "green", "red", "nir")


class Task:
    """A fixed set of tiles plus a seeded split that every arm shares."""

    def __init__(
        self,
        manifest: TaskManifest,
        images: np.ndarray,
        labels: np.ndarray,
        images_t0: np.ndarray | None = None,
    ) -> None:
        self.manifest = manifest
        self.name = manifest.name
        ids = tuple(f"{manifest.name}-{i:04d}" for i in range(len(images)))
        earlier = None if images_t0 is None else np.asarray(images_t0, dtype=np.float64)
        self._batch = Batch(
            images=np.asarray(images, dtype=np.float64),
            labels=np.asarray(labels),
            band_names=manifest.bands,
            ids=ids,
            images_t0=earlier,
        )

    def __len__(self) -> int:
        return self._batch.n

    def batch(self) -> Batch:
        """A copy of every tile, in fixture order."""

        return self._batch.subset(np.arange(self._batch.n))

    def split(self, seed: int, train_frac: float = 0.6, val_frac: float = 0.2) -> Split:
        """Permute tiles with ``seed`` and cut train / validation / test.

        Fractions are rounded, then shrunk so each side keeps at least one
        tile. The permutation depends on ``seed`` and the tile count, not on
        which arm is about to be fit.
        """

        if not 0.0 < train_frac < 1.0 or not 0.0 < val_frac < 1.0:
            raise ValueError("train_frac and val_frac must be in (0, 1)")
        if train_frac + val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must leave a test remainder")
        count = self._batch.n
        if count < 3:
            raise ValueError("a task needs at least 3 tiles to split")
        rng = np.random.default_rng(seed)
        order = rng.permutation(count)
        n_train = max(1, int(round(count * train_frac)))
        n_val = max(1, int(round(count * val_frac)))
        while n_train + n_val >= count:
            if n_train >= n_val and n_train > 1:
                n_train -= 1
            elif n_val > 1:
                n_val -= 1
            else:
                raise ValueError("cannot form a non-empty train, validation, and test split")
        train_index = order[:n_train]
        val_index = order[n_train : n_train + n_val]
        test_index = order[n_train + n_val :]
        full = self.batch()
        return Split(
            train=full.subset(train_index),
            val=full.subset(val_index),
            test=full.subset(test_index),
            seed=int(seed),
        )


def synthetic_segmentation(
    n_tiles: int = 16,
    height: int = 16,
    width: int = 16,
    seed: int = 20261217,
    threshold: float = 0.25,
) -> Task:
    """Binary cover whose label is ``NDVI > threshold`` on every pixel."""

    rng = np.random.default_rng(seed)
    images = np.zeros((n_tiles, height, width, 4), dtype=np.float64)
    labels = np.zeros((n_tiles, height, width), dtype=np.uint8)
    rows, cols = np.mgrid[0:height, 0:width]
    for tile in range(n_tiles):
        center_y = float(rng.uniform(0, height - 1))
        center_x = float(rng.uniform(0, width - 1))
        sigma = float(rng.uniform(2.5, 5.5))
        blob = np.exp(-((rows - center_y) ** 2 + (cols - center_x) ** 2) / (2.0 * sigma**2))
        blue = rng.uniform(0.03, 0.12, size=(height, width))
        green = rng.uniform(0.04, 0.20, size=(height, width))
        red = np.clip(0.08 + 0.25 * (1.0 - blob) + rng.normal(0, 0.005, size=(height, width)), 0.02, 0.9)
        nir = np.clip(0.12 + 0.75 * blob + rng.normal(0, 0.005, size=(height, width)), 0.02, 0.95)
        images[tile, :, :, 0] = blue
        images[tile, :, :, 1] = green
        images[tile, :, :, 2] = red
        images[tile, :, :, 3] = nir
        ndvi = (nir - red) / (nir + red)
        labels[tile] = (ndvi > threshold).astype(np.uint8)
        if int(labels[tile].min()) == int(labels[tile].max()):
            red = np.clip(0.35 - 0.2 * blob, 0.02, 0.9)
            nir = np.clip(0.10 + 0.80 * blob, 0.02, 0.95)
            images[tile, :, :, 2] = red
            images[tile, :, :, 3] = nir
            ndvi = (nir - red) / (nir + red)
            labels[tile] = (ndvi > threshold).astype(np.uint8)
    manifest = TaskManifest(
        name="synthetic-seg",
        kind="segmentation",
        licence="synthetic",
        licence_note="Generated by eo-baseline-bench. Not a redistribution of a third-party dataset.",
        bands=_BANDS,
        description="Vegetation-like blobs whose label is an NDVI threshold.",
    )
    return Task(manifest, images, labels)


def synthetic_spatial(
    n_tiles: int = 16,
    height: int = 16,
    width: int = 16,
    seed: int = 20261218,
) -> Task:
    """Labels follow a Laplacian of a smooth field, not a per-pixel ratio."""

    rng = np.random.default_rng(seed)
    images = np.zeros((n_tiles, height, width, 4), dtype=np.float64)
    labels = np.zeros((n_tiles, height, width), dtype=np.uint8)
    for tile in range(n_tiles):
        field = rng.normal(0.0, 1.0, size=(height, width))
        smooth = _box_mean(_box_mean(field))
        lap = smooth - _neighbor_mean(smooth)
        cutoff = float(np.quantile(lap, 0.62))
        labels[tile] = (lap > cutoff).astype(np.uint8)
        base = smooth - smooth.min()
        peak = float(base.max())
        base = base / peak if peak > 0 else np.full_like(base, 0.4)
        noise = rng.normal(0.0, 0.01, size=(height, width, 4))
        for channel, scale in enumerate((0.25, 0.40, 0.55, 0.70)):
            images[tile, :, :, channel] = np.clip(scale * base + 0.05, 0.0, 1.0)
        images[tile] = np.clip(images[tile] + noise, 0.0, 1.0)
        if int(labels[tile].min()) == int(labels[tile].max()):
            labels[tile, : height // 2, :] = 1
    manifest = TaskManifest(
        name="synthetic-spatial",
        kind="segmentation",
        licence="synthetic",
        licence_note="Generated by eo-baseline-bench. Not a redistribution of a third-party dataset.",
        bands=_BANDS,
        description="Labels depend on local contrast. A per-pixel index does not see the rule.",
    )
    return Task(manifest, images, labels)


def synthetic_change(
    n_tiles: int = 16,
    height: int = 16,
    width: int = 16,
    seed: int = 20261219,
    threshold: float = 0.15,
) -> Task:
    """Change labels are ``|NDVI_t1 - NDVI_t0| > threshold`` inside a shifted patch."""

    rng = np.random.default_rng(seed)
    images_t0 = np.zeros((n_tiles, height, width, 4), dtype=np.float64)
    images_t1 = np.zeros_like(images_t0)
    labels = np.zeros((n_tiles, height, width), dtype=np.uint8)
    for tile in range(n_tiles):
        blue = rng.uniform(0.03, 0.12, size=(height, width))
        green = rng.uniform(0.04, 0.18, size=(height, width))
        red = rng.uniform(0.08, 0.30, size=(height, width))
        nir = rng.uniform(0.15, 0.45, size=(height, width))
        images_t0[tile] = np.stack((blue, green, red, nir), axis=-1)
        images_t1[tile] = images_t0[tile].copy()
        top = int(rng.integers(0, max(1, height // 3)))
        left = int(rng.integers(0, max(1, width // 3)))
        box_h = int(rng.integers(max(3, height // 5), max(4, height // 2)))
        box_w = int(rng.integers(max(3, width // 5), max(4, width // 2)))
        images_t1[tile, top : top + box_h, left : left + box_w, 3] = np.clip(
            images_t1[tile, top : top + box_h, left : left + box_w, 3] + 0.45,
            0.0,
            1.0,
        )
        images_t1[tile, top : top + box_h, left : left + box_w, 2] = np.clip(
            images_t1[tile, top : top + box_h, left : left + box_w, 2] - 0.12,
            0.02,
            1.0,
        )
    ndvi_t0 = index_image(images_t0, _BANDS, "ndvi")
    ndvi_t1 = index_image(images_t1, _BANDS, "ndvi")
    labels = (np.abs(ndvi_t1 - ndvi_t0) > threshold).astype(np.uint8)
    manifest = TaskManifest(
        name="synthetic-change",
        kind="change",
        licence="synthetic",
        licence_note="Generated by eo-baseline-bench. Not a redistribution of a third-party dataset.",
        bands=_BANDS,
        description="Two dates. The label is a threshold on the absolute NDVI change.",
    )
    return Task(manifest, images_t1, labels, images_t0=images_t0)


def task_by_name(name: str) -> Task:
    """Build a packaged synthetic task by its CLI name."""

    builders: dict[str, TaskBuilder] = {
        "synthetic-seg": synthetic_segmentation,
        "synthetic-spatial": synthetic_spatial,
        "synthetic-change": synthetic_change,
    }
    try:
        return builders[name]()
    except KeyError as exc:
        known = ", ".join(sorted(builders))
        raise ValueError(f"unknown task {name!r}; known tasks: {known}") from exc


def _box_mean(field: np.ndarray) -> np.ndarray:
    padded = np.pad(field, 1, mode="reflect")
    total = np.zeros_like(field, dtype=np.float64)
    height, width = field.shape
    for row in range(3):
        for col in range(3):
            total += padded[row : row + height, col : col + width]
    return total / 9.0


def _neighbor_mean(field: np.ndarray) -> np.ndarray:
    """Mean of the 8-neighborhood, excluding the center pixel."""

    padded = np.pad(field, 1, mode="reflect")
    total = np.zeros_like(field, dtype=np.float64)
    height, width = field.shape
    for row in range(3):
        for col in range(3):
            if row == 1 and col == 1:
                continue
            total += padded[row : row + height, col : col + width]
    return total / 8.0
