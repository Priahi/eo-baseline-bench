"""Tile batches, splits, and task manifests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Kind = Literal["baseline", "model"]
TaskKind = Literal["segmentation", "change"]
TaskRole = Literal["fixture", "dataset"]


@dataclass(frozen=True)
class TaskManifest:
    """Licence and band contract for one task.

    ``role`` is ``fixture`` for the in-package smoke generators and
    ``dataset`` for arrays the caller loaded. A fixture result is not
    benchmark evidence. A dataset adapter should fill ``licence`` from
    that dataset's own terms.
    """

    name: str
    kind: TaskKind
    licence: str
    licence_note: str
    bands: tuple[str, ...]
    description: str
    role: TaskRole = "dataset"


@dataclass
class Batch:
    """Aligned tiles.

    ``images`` has shape ``(N, H, W, C)`` and ``labels`` has shape
    ``(N, H, W)`` with values 0 or 1. ``images_t0`` is the earlier date for
    a change task and is otherwise ``None``.
    """

    images: np.ndarray
    labels: np.ndarray
    band_names: tuple[str, ...]
    ids: tuple[str, ...]
    images_t0: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.images = np.asarray(self.images, dtype=np.float64)
        self.labels = np.asarray(self.labels)
        if self.images.ndim != 4:
            raise ValueError("images must have shape (N, H, W, C)")
        if self.labels.shape != self.images.shape[:3]:
            raise ValueError("labels must have shape (N, H, W) matching images")
        if not np.isfinite(self.images).all():
            raise ValueError("images must be finite")
        if not np.isin(self.labels, (0, 1)).all():
            raise ValueError("labels must be binary (0 or 1)")
        self.labels = self.labels.astype(np.uint8, copy=False)
        if self.images.shape[-1] != len(self.band_names):
            raise ValueError("band_names length must match the channel axis")
        if len(set(self.band_names)) != len(self.band_names):
            raise ValueError("band names must be unique")
        if len(self.ids) != self.images.shape[0]:
            raise ValueError("ids length must match the tile axis")
        if self.images_t0 is not None:
            self.images_t0 = np.asarray(self.images_t0, dtype=np.float64)
            if self.images_t0.shape != self.images.shape:
                raise ValueError("images_t0 must match images")
            if not np.isfinite(self.images_t0).all():
                raise ValueError("images_t0 must be finite")

    @property
    def n(self) -> int:
        return int(self.images.shape[0])

    def subset(self, index: np.ndarray) -> Batch:
        """Return a copy of the tiles at ``index``."""

        picked = np.asarray(index, dtype=int)
        earlier = None if self.images_t0 is None else self.images_t0[picked].copy()
        return Batch(
            images=self.images[picked].copy(),
            labels=self.labels[picked].copy(),
            band_names=self.band_names,
            ids=tuple(self.ids[int(i)] for i in picked),
            images_t0=earlier,
        )


@dataclass(frozen=True)
class Split:
    """One train / validation / test partition. The same split is reused for every arm."""

    train: Batch
    val: Batch
    test: Batch
    seed: int
