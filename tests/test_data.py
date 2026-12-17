"""Dataset loaders and spatial groups."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eo_baseline_bench.data import load_chips, load_npz, resolve_task


def _write_npz(path: Path, *, groups: bool = True) -> None:
    images = np.linspace(0.0, 1.0, num=6 * 4 * 4 * 3, dtype=np.float64).reshape(6, 4, 4, 3)
    labels = np.zeros((6, 4, 4), dtype=np.uint8)
    labels[:, :, :2] = 1
    payload = {
        "images": images,
        "labels": labels,
        "band_names": np.array(["red", "green", "nir"]),
        "name": np.array("site"),
        "licence": np.array("CC-BY-4.0"),
        "licence_note": np.array("local chips"),
        "description": np.array("unit dataset"),
        "kind": np.array("segmentation"),
    }
    if groups:
        payload["groups"] = np.array(["a", "a", "b", "b", "c", "c"])
    np.savez(path, **payload)


def test_npz_loader_keeps_groups_inside_one_split(tmp_path: Path):
    path = tmp_path / "chips.npz"
    _write_npz(path)
    task = load_npz(path)
    assert task.manifest.role == "dataset"
    assert task.manifest.licence == "CC-BY-4.0"
    assert task.manifest.bands == ("red", "green", "nir")
    split = task.split(1)
    group_of = {
        f"site-{index:04d}": group
        for index, group in enumerate(("a", "a", "b", "b", "c", "c"))
    }
    seen: dict[str, str] = {}
    for part, batch in (("train", split.train), ("val", split.val), ("test", split.test)):
        for tile_id in batch.ids:
            group = group_of[tile_id]
            assert seen.setdefault(group, part) == part
    assert len(seen) == 3


def test_chip_directory_round_trip(tmp_path: Path):
    root = tmp_path / "dataset"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rng = np.random.default_rng(0)
    groups = ("north", "north", "south", "south", "east", "east")
    for index, _group in enumerate(groups):
        chip = rng.random((5, 5, 2))
        label = np.zeros((5, 5), dtype=np.uint8)
        label[:, : index % 3 + 1] = 1
        np.save(root / "images" / f"tile{index}.npy", chip)
        np.save(root / "labels" / f"tile{index}.npy", label)
    (root / "meta.json").write_text(
        json.dumps(
            {
                "name": "blocks",
                "kind": "segmentation",
                "licence": "CC-BY-4.0",
                "licence_note": "synthetic chips for the loader test",
                "bands": ["red", "nir"],
                "description": "directory loader",
            }
        ),
        encoding="utf-8",
    )
    (root / "groups.csv").write_text(
        "id,group\n"
        + "\n".join(
            f"tile{index},{group}" for index, group in enumerate(groups)
        )
        + "\n",
        encoding="utf-8",
    )
    task = load_chips(root)
    assert task.manifest.name == "blocks"
    assert task.manifest.bands == ("red", "nir")
    assert task.batch().n == 6
    split = task.split(0)
    covered = set(split.train.ids) | set(split.val.ids) | set(split.test.ids)
    assert covered == set(task.batch().ids)
    assert set(split.train.ids).isdisjoint(split.test.ids)


def test_directory_without_groups_still_splits_tiles(tmp_path: Path):
    root = tmp_path / "loose"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for index in range(4):
        np.save(root / "images" / f"t{index}.npy", np.full((3, 3, 1), index / 10))
        label = np.zeros((3, 3), dtype=np.uint8)
        label[0, 0] = 1
        np.save(root / "labels" / f"t{index}.npy", label)
    task = load_chips(root)
    assert task.manifest.role == "dataset"
    assert task.manifest.licence == "unspecified"
    split = task.split(0)
    assert split.train.n >= 1 and split.val.n >= 1 and split.test.n >= 1


def test_resolve_task_uses_a_path_and_rejects_an_unknown_name(tmp_path: Path):
    path = tmp_path / "chips.npz"
    _write_npz(path, groups=False)
    loaded = resolve_task(str(path))
    assert loaded.name == "site"
    with pytest.raises(ValueError, match="synthetic-seg"):
        resolve_task("missing-task")


def test_meta_rejects_unknown_keys(tmp_path: Path):
    root = tmp_path / "bad"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    for index in range(3):
        np.save(root / "images" / f"t{index}.npy", np.zeros((2, 2, 1)))
        np.save(root / "labels" / f"t{index}.npy", np.zeros((2, 2), dtype=np.uint8))
    (root / "meta.json").write_text('{"secret": "no"}', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        load_chips(root)


def test_geotiff_chips_when_a_reader_is_installed(tmp_path: Path):
    tifffile = pytest.importorskip("tifffile")
    root = tmp_path / "tif"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    image = np.zeros((4, 4, 2), dtype=np.float32)
    image[..., 1] = 0.8
    label = np.zeros((4, 4), dtype=np.uint8)
    label[:, :2] = 1
    for index in range(3):
        tifffile.imwrite(
            root / "images" / f"t{index}.tif",
            image,
            photometric="minisblack",
            planarconfig="contig",
        )
        tifffile.imwrite(root / "labels" / f"t{index}.tif", label)
    task = load_chips(root)
    assert task.batch().images.shape == (3, 4, 4, 2)
    assert int(task.batch().labels.sum()) == 3 * 4 * 2


def test_npy_refuses_pickled_objects(tmp_path: Path):
    root = tmp_path / "pickled"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    np.save(root / "images" / "a.npy", np.array({"not": "an image"}))
    np.save(root / "labels" / "a.npy", np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises((ValueError, OSError)):
        load_chips(root)
