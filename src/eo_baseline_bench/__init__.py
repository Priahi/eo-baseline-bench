"""Baseline-first evaluation for Earth-observation models.

Every arm is scored on the same splits, operating points are chosen on
validation, and claims of improvement are paired across seeds.
The packaged synthetic tasks are smoke fixtures, not benchmark evidence.
"""

from __future__ import annotations

from eo_baseline_bench.arms import (
    Arm,
    CallableArm,
    ConstantArm,
    EncoderTrainModeError,
    LogisticArm,
    PersistenceArm,
    RandomForestArm,
    RidgeArm,
    SpectralIndexArm,
)
from eo_baseline_bench.catalog import known_arms, make_arm
from eo_baseline_bench.data import load_chips, load_npz, load_task, resolve_task
from eo_baseline_bench.guard import CollapseError, CollapseGuard
from eo_baseline_bench.models import EmbeddingAdapter, TimmEncoderAdapter, TorchUNet
from eo_baseline_bench.runner import RunResult, run, write_results
from eo_baseline_bench.tasks import (
    Task,
    synthetic_change,
    synthetic_segmentation,
    synthetic_spatial,
)
from eo_baseline_bench.types import Batch, Split, TaskManifest

__version__ = "0.1.0"

__all__ = [
    "Arm",
    "Batch",
    "CallableArm",
    "CollapseError",
    "CollapseGuard",
    "ConstantArm",
    "EmbeddingAdapter",
    "EncoderTrainModeError",
    "LogisticArm",
    "PersistenceArm",
    "RandomForestArm",
    "RidgeArm",
    "RunResult",
    "SpectralIndexArm",
    "Split",
    "Task",
    "TaskManifest",
    "TimmEncoderAdapter",
    "TorchUNet",
    "__version__",
    "known_arms",
    "load_chips",
    "load_npz",
    "load_task",
    "make_arm",
    "resolve_task",
    "run",
    "synthetic_change",
    "synthetic_segmentation",
    "synthetic_spatial",
    "write_results",
]
