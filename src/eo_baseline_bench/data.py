"""Load a real chip dataset from a ``.npz`` archive or a directory.

NumPy archives and ``.npy`` chips are read with ``allow_pickle=False``.
GeoTIFF chips are read with rasterio when it is installed, otherwise with
tifffile. Neither reader is imported unless a ``.tif`` file is opened.

Spatial groups, when present, are stored on the task and kept intact by
``Task.split``. A loaded task has role ``dataset`` unless the file says
``fixture``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from eo_baseline_bench.optional import optional_module
from eo_baseline_bench.tasks import Task, task_by_name
from eo_baseline_bench.types import TaskKind, TaskManifest, TaskRole

_rasterio = optional_module("rasterio")
_tifffile = optional_module("tifffile")

_CHIP_SUFFIXES = {".npy", ".tif", ".tiff"}
_META_KEYS = {"name", "kind", "licence", "licence_note", "bands", "description", "role"}
_GEO_HINT = 'pip install "eo-baseline-bench[geo]"'


def load_npz(path: str | Path) -> Task:
    """Load ``images`` and ``labels`` from an ``.npz`` archive.

    Required arrays: ``images`` with shape ``(N, H, W, C)`` and ``labels``
    with shape ``(N, H, W)`` and values 0 or 1. Optional arrays: ``images_t0``,
    ``band_names``, ``ids``, ``groups``. Optional scalar strings: ``name``,
    ``kind``, ``licence``, ``licence_note``, ``description``, ``role``.
    """

    source = Path(path)
    if source.suffix != ".npz":
        raise ValueError(f"{source} is not an .npz file")
    with np.load(source, allow_pickle=False) as archive:
        if "images" not in archive.files or "labels" not in archive.files:
            raise ValueError("npz archive needs 'images' and 'labels' arrays")
        images = np.asarray(archive["images"], dtype=np.float64).copy()
        labels = np.asarray(archive["labels"]).copy()
        earlier = None
        if "images_t0" in archive.files:
            earlier = np.asarray(archive["images_t0"], dtype=np.float64).copy()
        band_names = _optional_strings(archive, "band_names")
        ids = _optional_strings(archive, "ids")
        groups = _optional_strings(archive, "groups")
        meta = {
            "name": _optional_scalar(archive, "name"),
            "kind": _optional_scalar(archive, "kind"),
            "licence": _optional_scalar(archive, "licence"),
            "licence_note": _optional_scalar(archive, "licence_note"),
            "description": _optional_scalar(archive, "description"),
            "role": _optional_scalar(archive, "role"),
        }
    return _task_from_arrays(
        images,
        labels,
        earlier,
        band_names=band_names,
        ids=ids,
        groups=groups,
        meta=meta,
        default_name=source.stem,
    )


def load_chips(path: str | Path) -> Task:
    """Load a directory of matching image and label chips.

    Layout::

        dataset/images/<id>.npy|tif
        dataset/labels/<id>.npy|tif
        dataset/images_t0/<id>.*    optional, same ids
        dataset/meta.json           optional
        dataset/groups.csv          optional header: id,group

    ``.npy`` chips are channels-last ``(H, W)`` or ``(H, W, C)``. rasterio
    reads a GeoTIFF band axis directly. tifffile treats the one axis of length
    at most 16 that is smaller than the other two as the bands. Ids are the
    file stems. Without ``groups.csv``, ``Task.split`` permutes tiles
    independently.
    """

    root = Path(path)
    if not root.is_dir():
        raise ValueError(f"{root} is not a chip directory")
    image_dir = root / "images"
    label_dir = root / "labels"
    if not image_dir.is_dir() or not label_dir.is_dir():
        raise ValueError(f"{root} needs images/ and labels/ directories")
    images_by_id = _listed_chips(image_dir)
    labels_by_id = _listed_chips(label_dir)
    if not images_by_id:
        raise ValueError(f"{image_dir} has no .npy or GeoTIFF chips")
    missing = [chip_id for chip_id in images_by_id if chip_id not in labels_by_id]
    extra = [chip_id for chip_id in labels_by_id if chip_id not in images_by_id]
    if missing or extra:
        raise ValueError(f"image and label ids differ; missing labels {missing}, extra labels {extra}")
    ids = tuple(sorted(images_by_id))
    image_stack = _stack([_read_chip(images_by_id[chip_id]) for chip_id in ids], "images")
    label_stack = _stack_labels([_read_label(labels_by_id[chip_id]) for chip_id in ids])
    earlier = _load_earlier(root / "images_t0", ids, image_stack.shape)
    meta = _read_meta(root / "meta.json")
    groups = None
    groups_path = root / "groups.csv"
    if groups_path.is_file():
        groups = _read_groups(groups_path, ids)
    bands = meta.get("bands")
    if bands is not None and not isinstance(bands, list):
        raise ValueError("meta.json bands must be a list of names")
    band_names = None if bands is None else tuple(str(item) for item in bands)
    return _task_from_arrays(
        image_stack,
        label_stack,
        earlier,
        band_names=band_names,
        ids=ids,
        groups=groups,
        meta={key: meta.get(key) for key in _META_KEYS if key != "bands"},
        default_name=root.name,
    )


def load_task(path: str | Path) -> Task:
    """Load an ``.npz`` file or a chip directory."""

    source = Path(path)
    if source.is_file() and source.suffix == ".npz":
        return load_npz(source)
    if source.is_dir():
        return load_chips(source)
    raise ValueError(f"{source} is not an .npz file or a chip directory")


def resolve_task(name: str) -> Task:
    """Load ``name`` when it is an existing path, otherwise build a smoke fixture."""

    candidate = Path(name)
    if candidate.exists():
        return load_task(candidate)
    return task_by_name(name)


def _task_from_arrays(
    images: np.ndarray,
    labels: np.ndarray,
    images_t0: np.ndarray | None,
    *,
    band_names: tuple[str, ...] | None,
    ids: tuple[str, ...] | None,
    groups: tuple[str, ...] | None,
    meta: dict[str, Any],
    default_name: str,
) -> Task:
    if images.ndim != 4:
        raise ValueError("images must have shape (N, H, W, C)")
    channels = int(images.shape[-1])
    names = band_names if band_names is not None else tuple(f"band{i}" for i in range(channels))
    if len(names) != channels:
        raise ValueError(f"{len(names)} band names for {channels} channels")
    kind = _kind(meta.get("kind"), images_t0 is not None)
    role = _role(meta.get("role"))
    licence = _as_text(meta.get("licence"), "unspecified")
    if licence == "unspecified":
        licence_note = _as_text(
            meta.get("licence_note"),
            "No licence was provided. Record the dataset terms before citing a result.",
        )
    else:
        licence_note = _as_text(meta.get("licence_note"), "Licence text supplied with the dataset file.")
    manifest = TaskManifest(
        name=_as_text(meta.get("name"), default_name),
        kind=kind,
        licence=licence,
        licence_note=licence_note,
        bands=names,
        description=_as_text(meta.get("description"), "Loaded chip dataset."),
        role=role,
    )
    return Task(manifest, images, labels, images_t0=images_t0, groups=groups, ids=ids)


def _kind(value: object, has_t0: bool) -> TaskKind:
    if value is None:
        return "change" if has_t0 else "segmentation"
    text = str(value)
    if text not in ("segmentation", "change"):
        raise ValueError("kind must be 'segmentation' or 'change'")
    if text == "change" and not has_t0:
        raise ValueError("a change task needs images_t0")
    if text == "segmentation" and has_t0:
        raise ValueError("images_t0 is set; kind must be 'change'")
    if text == "change":
        return "change"
    return "segmentation"


def _role(value: object) -> TaskRole:
    if value is None:
        return "dataset"
    text = str(value)
    if text == "dataset":
        return "dataset"
    if text == "fixture":
        return "fixture"
    raise ValueError("role must be 'dataset' or 'fixture'")


def _as_text(value: object, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    return text


def _optional_scalar(archive: np.lib.npyio.NpzFile, key: str) -> str | None:
    if key not in archive.files:
        return None
    value = archive[key]
    if isinstance(value, np.ndarray) and value.shape == ():
        item = value.item()
        if isinstance(item, bytes):
            return item.decode("utf-8")
        return str(item)
    raise ValueError(f"npz field {key} must be a scalar string")


def _optional_strings(archive: np.lib.npyio.NpzFile, key: str) -> tuple[str, ...] | None:
    if key not in archive.files:
        return None
    value = np.asarray(archive[key])
    if value.ndim != 1:
        raise ValueError(f"npz field {key} must be a 1-d list of strings")
    return tuple(_item_text(item) for item in value.tolist())


def _item_text(item: object) -> str:
    if isinstance(item, bytes):
        return item.decode("utf-8")
    return str(item)


def _read_meta(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("meta.json must be a JSON object")
    unknown = sorted(set(payload) - _META_KEYS)
    if unknown:
        raise ValueError(f"meta.json has unknown keys: {unknown}")
    return payload


def _read_groups(path: Path, ids: tuple[str, ...]) -> tuple[str, ...]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or ()
        if "id" not in fieldnames or "group" not in fieldnames:
            raise ValueError("groups.csv needs a header with columns id and group")
        rows = list(reader)
    mapping: dict[str, str] = {}
    for row in rows:
        chip_id = (row.get("id") or "").strip()
        group = (row.get("group") or "").strip()
        if not chip_id or not group:
            raise ValueError("groups.csv has an empty id or group")
        if chip_id in mapping:
            raise ValueError(f"groups.csv repeats id {chip_id}")
        mapping[chip_id] = group
    missing = [chip_id for chip_id in ids if chip_id not in mapping]
    extra = [chip_id for chip_id in mapping if chip_id not in ids]
    if missing or extra:
        raise ValueError(f"groups.csv does not match chip ids; missing {missing}, extra {extra}")
    return tuple(mapping[chip_id] for chip_id in ids)


def _listed_chips(folder: Path) -> dict[str, Path]:
    root = folder.resolve()
    found: dict[str, Path] = {}
    for path in sorted(folder.iterdir(), key=lambda item: item.name):
        if path.name.startswith(".") or not path.is_file():
            continue
        if path.suffix.lower() not in _CHIP_SUFFIXES:
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError(f"{path.name} resolves outside {folder}")
        chip_id = path.stem
        if chip_id in found:
            raise ValueError(f"duplicate chip id {chip_id} in {folder}")
        found[chip_id] = path
    return found


def _load_earlier(folder: Path, ids: tuple[str, ...], image_shape: tuple[int, ...]) -> np.ndarray | None:
    if not folder.exists():
        return None
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a directory")
    found = _listed_chips(folder)
    missing = [chip_id for chip_id in ids if chip_id not in found]
    extra = [chip_id for chip_id in found if chip_id not in ids]
    if missing or extra:
        raise ValueError(f"images_t0 ids differ from images; missing {missing}, extra {extra}")
    stack = _stack([_read_chip(found[chip_id]) for chip_id in ids], "images_t0")
    if stack.shape != image_shape:
        raise ValueError(f"images_t0 shape {stack.shape} does not match images {image_shape}")
    return stack


def _stack(arrays: list[np.ndarray], label: str) -> np.ndarray:
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise ValueError(f"{label} chips must share a shape, found {sorted(shapes)}")
    return np.stack(arrays, axis=0).astype(np.float64, copy=False)


def _stack_labels(arrays: list[np.ndarray]) -> np.ndarray:
    shapes = {array.shape for array in arrays}
    if len(shapes) != 1:
        raise ValueError(f"label chips must share a shape, found {sorted(shapes)}")
    return np.stack(arrays, axis=0)


def _read_chip(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return _channels_last_numpy(np.asarray(np.load(path, allow_pickle=False)))
    if suffix in {".tif", ".tiff"}:
        return _read_geotiff(path)
    raise ValueError(f"unsupported chip suffix {suffix} at {path.name}")


def _read_label(path: Path) -> np.ndarray:
    array = _read_chip(path)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"label {path.name} must be a single band, got {array.shape}")
    return array


def _channels_last_numpy(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return array[:, :, None]
    if array.ndim == 3:
        return array
    raise ValueError(f"a NumPy chip must have shape (H, W) or (H, W, C), got {array.shape}")


def _read_geotiff(path: Path) -> np.ndarray:
    if _rasterio is not None:
        with _rasterio.open(path) as src:
            data = np.asarray(src.read())
        if data.ndim == 2:
            return data[:, :, None]
        return np.moveaxis(data, 0, -1)
    if _tifffile is not None:
        return _read_tifffile(path)
    raise ImportError(
        "Reading GeoTIFF chips needs rasterio or tifffile. "
        f"Install tifffile with {_GEO_HINT}."
    )


def _read_tifffile(path: Path) -> np.ndarray:
    if _tifffile is None:
        raise ImportError(f"tifffile is not installed. Install it with {_GEO_HINT}.")
    data = np.asarray(_tifffile.imread(path))
    if data.ndim == 2:
        return data[:, :, None]
    if data.ndim != 3:
        raise ValueError(f"{path.name} has shape {data.shape}; expected (H, W) or a 3-d raster")
    band_axis = _band_axis(data.shape, path.name)
    if band_axis != 2:
        data = np.moveaxis(data, band_axis, -1)
    return data


def _band_axis(shape: tuple[int, ...], name: str) -> int:
    """Pick the band axis: the one axis that is smaller than the other two and at most 16."""

    candidates = [
        axis
        for axis, size in enumerate(shape)
        if size <= 16 and all(size < shape[other] for other in range(3) if other != axis)
    ]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"{name} has shape {shape}. The band axis is ambiguous for tifffile. "
        "Save the chip as channels-last .npy, or install rasterio."
    )
