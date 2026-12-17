"""Normalized-difference indices looked up by band name.

The formulas are the ordinary published ones: NDVI (Rouse et al., 1974) and
the same ``(a - b) / (a + b)`` pattern for NDWI, NDBI, and NBR. Bands are
selected by name so a channel permutation that keeps the names correct does
not change the index.
"""

from __future__ import annotations

import numpy as np

# (high band, low band) in the usual written form (a - b) / (a + b).
NORMALIZED_DIFFERENCES: dict[str, tuple[str, str]] = {
    "ndvi": ("nir", "red"),
    "ndwi": ("green", "nir"),
    "ndbi": ("swir", "nir"),
    "nbr": ("nir", "swir"),
}

_EPS = 1e-8


def normalized_difference(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Return ``(high - low) / (high + low)``, with a tiny denominator floor."""

    denom = np.asarray(high, dtype=np.float64) + np.asarray(low, dtype=np.float64)
    denom = np.where(np.abs(denom) < _EPS, np.where(denom < 0.0, -_EPS, _EPS), denom)
    return (np.asarray(high, dtype=np.float64) - np.asarray(low, dtype=np.float64)) / denom


def available_indices(band_names: tuple[str, ...]) -> tuple[str, ...]:
    """Indices whose two bands are both present, in a stable order."""

    return tuple(
        name
        for name, (high, low) in NORMALIZED_DIFFERENCES.items()
        if high in band_names and low in band_names
    )


def index_image(images: np.ndarray, band_names: tuple[str, ...], name: str) -> np.ndarray:
    """Compute one named index. ``images`` is ``(N, H, W, C)``."""

    try:
        high_name, low_name = NORMALIZED_DIFFERENCES[name]
    except KeyError as exc:
        known = ", ".join(NORMALIZED_DIFFERENCES)
        raise ValueError(f"unknown index {name!r}; known indices: {known}") from exc
    missing = [band for band in (high_name, low_name) if band not in band_names]
    if missing:
        raise ValueError(
            f"index {name} needs bands {missing}, batch has {list(band_names)}"
        )
    high = images[..., band_names.index(high_name)]
    low = images[..., band_names.index(low_name)]
    return normalized_difference(high, low)


def local_mean(images: np.ndarray) -> np.ndarray:
    """3x3 reflect-padded mean.

    ``images`` is ``(H, W)`` or ``(N, H, W, C)``. The result has the same shape.
    """

    array = np.asarray(images, dtype=np.float64)
    if array.ndim == 2:
        return _local_mean_nchw(array[None, :, :, None])[0, :, :, 0]
    if array.ndim != 4:
        raise ValueError("local_mean expects (H, W) or (N, H, W, C)")
    return _local_mean_nchw(array)


def design_matrix(
    images: np.ndarray,
    band_names: tuple[str, ...],
    images_t0: np.ndarray | None,
) -> np.ndarray:
    """Per-pixel features, shape ``(N * H * W, F)``.

    Columns for one date are the band values, each available normalized
    difference, and the 3x3 mean of each band. A change batch appends the
    same columns for ``images_t0``, then the absolute band differences and
    the absolute index differences.
    """

    current = _frame(images, band_names)
    if images_t0 is None:
        return current.reshape(-1, current.shape[-1])
    previous = _frame(images_t0, band_names)
    band_count = int(images.shape[-1])
    index_count = len(available_indices(band_names))
    parts = [
        current,
        previous,
        np.abs(current[..., :band_count] - previous[..., :band_count]),
    ]
    if index_count:
        start = band_count
        stop = band_count + index_count
        parts.append(np.abs(current[..., start:stop] - previous[..., start:stop]))
    stacked = np.concatenate(parts, axis=-1)
    return stacked.reshape(-1, stacked.shape[-1])


def _frame(images: np.ndarray, band_names: tuple[str, ...]) -> np.ndarray:
    parts: list[np.ndarray] = [np.asarray(images, dtype=np.float64)]
    names = available_indices(band_names)
    if names:
        parts.append(np.stack([index_image(images, band_names, name) for name in names], axis=-1))
    parts.append(local_mean(images))
    return np.concatenate(parts, axis=-1)


def _local_mean_nchw(images: np.ndarray) -> np.ndarray:
    height = int(images.shape[1])
    width = int(images.shape[2])
    padded = np.pad(images, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    total = np.zeros_like(images, dtype=np.float64)
    for row in range(3):
        for col in range(3):
            total += padded[:, row : row + height, col : col + width, :]
    return total / 9.0
