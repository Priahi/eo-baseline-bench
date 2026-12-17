"""Optional PyTorch arms. The import checks run without PyTorch installed."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench import models as model_module
from eo_baseline_bench.metrics import binary_iou
from eo_baseline_bench.models import TimmEncoderAdapter, TorchUNet
from eo_baseline_bench.tasks import Task
from eo_baseline_bench.types import TaskManifest

try:
    import timm as _timm
except Exception:
    _timm = None


def test_torch_unet_reports_a_missing_install(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_module, "_torch", None)
    with pytest.raises(ImportError, match="PyTorch"):
        TorchUNet()


def test_timm_adapter_reports_a_missing_install(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_module, "_timm", None)
    monkeypatch.setattr(model_module, "_torch", object())
    with pytest.raises(ImportError, match="timm"):
        TimmEncoderAdapter("resnet18", pretrained=False)


def test_timm_adapter_does_not_pretend_an_untrained_trunk_is_pretrained():
    pytest.importorskip("torch")
    if _timm is None:
        pytest.skip("timm is not importable")
    arm = TimmEncoderAdapter("resnet18", pretrained=False, name="probe")
    assert "pretrained=false" in arm.implementation
    assert arm.pretrained is False


def test_torch_unet_learns_a_bright_square():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    tiles, size = 12, 8
    images = np.full((tiles, size, size, 1), 0.1, dtype=np.float64)
    labels = np.zeros((tiles, size, size), dtype=np.uint8)
    images[:, 2:6, 2:6, 0] = 0.9
    labels[:, 2:6, 2:6] = 1
    images = np.clip(images + rng.normal(0.0, 0.01, size=images.shape), 0.0, 1.0)
    manifest = TaskManifest(
        name="square",
        kind="segmentation",
        licence="synthetic",
        licence_note="unit test fixture, not benchmark evidence",
        bands=("gray",),
        description="bright square",
        role="fixture",
    )
    task = Task(manifest, images, labels)
    split = task.split(0)
    arm = TorchUNet(epochs=40, width=8, lr=0.05, batch_tiles=4)
    arm.fit(split.train, seed=0)
    assert arm.loss_first is not None and arm.loss_last is not None
    assert arm.loss_last < arm.loss_first
    arm.select(split.val)
    score = binary_iou(split.test.labels, arm.predict(split.test))
    assert score > 0.8
    assert arm.implementation == "torch-unet"
