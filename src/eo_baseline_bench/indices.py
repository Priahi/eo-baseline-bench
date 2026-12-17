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


def design_matrix(images: np.ndarray, band_names: tuple[str, ...], images_t0: np.ndarray | None) -> np.ndarray:
    """Per-pixel features: bands, available indices, and change features when ``images_t0`` is set.

    Returns an array of shape ``(N * H * W, F)``.
    """

    parts: list[np.ndarray] = [np.asarray(images, dtype=np.float64)]
    index_maps: list[np.ndarray] = []
    for name in available_indices(band_names):
        index_maps.append(index_image(images, band_names, name))
    if index_maps:
        parts.append(np.stack(index_maps, axis=-1))
    if images_t0 is not None:
        earlier = np.asarray(images_t0, dtype=np.float64)
        parts.append(earlier)
        parts.append(np.abs(np.asarray(images, dtype=np.float64) - earlier))
        if index_maps:
            previous = [index_image(earlier, band_names, name) for name in available_indices(band_names)]
            previous_stack = np.stack(previous, axis=-1)
            current_stack = np.stack(index_maps, axis=-1)
            parts.append(previous_stack)
            parts.append(np.abs(current_stack - previous_stack))
    stacked = np.concatenate(parts, axis=-1)
    return stacked.reshape(-1, stacked.shape[-1])
