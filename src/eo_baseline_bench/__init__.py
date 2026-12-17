"""Baseline-first evaluation for Earth-observation models.

Every arm is scored on the same splits, operating points are chosen on
validation, and claims of improvement are paired across seeds.
"""

from __future__ import annotations

from eo_baseline_bench.arms import (
    Arm,
    ConstantArm,
    EncoderTrainModeError,
    FoundationAdapter,
    PersistenceArm,
    RandomForestArm,
    ReferenceSpatialHook,
    SpectralIndexArm,
    UNetHook,
)
from eo_baseline_bench.guard import CollapseError, CollapseGuard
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
    "CollapseError",
    "CollapseGuard",
    "ConstantArm",
    "EncoderTrainModeError",
    "FoundationAdapter",
    "PersistenceArm",
    "RandomForestArm",
    "ReferenceSpatialHook",
    "RunResult",
    "SpectralIndexArm",
    "Split",
    "Task",
    "TaskManifest",
    "UNetHook",
    "__version__",
    "run",
    "synthetic_change",
    "synthetic_segmentation",
    "synthetic_spatial",
    "write_results",
]
