"""Names accepted by ``ebb run --arms``."""

from __future__ import annotations

from collections.abc import Callable

from eo_baseline_bench.arms import (
    Arm,
    ConstantArm,
    LogisticArm,
    PersistenceArm,
    RandomForestArm,
    RidgeArm,
    SpectralIndexArm,
)
from eo_baseline_bench.models import TorchUNet

_BUILDERS: dict[str, Callable[[], Arm]] = {
    "all-negative": lambda: ConstantArm(0.0, "all-negative"),
    "all-positive": lambda: ConstantArm(1.0, "all-positive"),
    "persistence": PersistenceArm,
    "index": SpectralIndexArm,
    "logistic": LogisticArm,
    "ridge": RidgeArm,
    "rf": RandomForestArm,
}


def make_arm(name: str) -> Arm:
    """Build one packaged arm by CLI name.

    ``unet`` constructs ``TorchUNet`` and raises ``ImportError`` when PyTorch
    is not installed. There is no packaged foundation-model arm: pass your
    encoder to ``EmbeddingAdapter`` or ``TimmEncoderAdapter``.
    """

    if name == "unet":
        return TorchUNet()
    try:
        return _BUILDERS[name]()
    except KeyError as exc:
        known = ", ".join([*sorted(_BUILDERS), "unet"])
        raise ValueError(f"unknown arm {name!r}; known arms: {known}") from exc


def known_arms() -> tuple[str, ...]:
    """CLI arm names, including ``unet``."""

    return tuple([*sorted(_BUILDERS), "unet"])
