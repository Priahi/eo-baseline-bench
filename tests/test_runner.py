"""Routing, paired tests, and the multi-seed runner."""

from __future__ import annotations

import numpy as np
import pytest

from eo_baseline_bench.arms import CallableArm, ConstantArm, SpectralIndexArm
from eo_baseline_bench.guard import CollapseError
from eo_baseline_bench.runner import Observation, route_arms, run, summarize
from eo_baseline_bench.tasks import synthetic_segmentation


def _observation(arm, kind, seed, test, val, cost, collapsed=False, implementation="unit"):
    return Observation(
        arm=arm,
        kind=kind,
        implementation=implementation,
        cost=cost,
        seed=seed,
        test_metric=test,
        val_metric=val,
        collapsed=collapsed,
        collapse_reason="constant hard prediction" if collapsed else "baseline-exempt",
        predict_ms_per_tile=1.0,
        fit_seconds=0.1,
        entropy=0.2,
        positive_rate=0.4,
        class_prior=0.4,
        test_ids=("a", "b"),
    )


def _panel():
    rows = []
    for seed in range(5):
        rows.append(_observation("index", "baseline", seed, 0.50, 0.50, 1.0))
        rows.append(_observation("rf", "baseline", seed, 0.40, 0.40, 2.0))
        rows.append(_observation("good", "model", seed, 0.80, 0.80, 5.0, implementation="hook"))
        rows.append(_observation("bad", "model", seed, 0.10, 0.10, 8.0, implementation="hook"))
    return rows


def test_route_prefers_the_cheaper_arm_inside_the_margin():
    routed = route_arms(
        val_means={"index": 0.90, "model": 0.905},
        costs={"index": 1.0, "model": 8.0},
        collapsed={"index": False, "model": False},
        margin=0.01,
        arm_order=["model", "index"],
    )
    assert routed["routed_arm"] == "index"
    assert routed["best_val_arm"] == "model"


def test_route_skips_collapsed_arms():
    routed = route_arms(
        val_means={"index": 0.40, "model": 0.99},
        costs={"index": 1.0, "model": 5.0},
        collapsed={"index": False, "model": True},
        margin=0.0,
        arm_order=["index", "model"],
    )
    assert routed["routed_arm"] == "index"
    assert routed["candidates"] == ["index"]


def test_summarize_pairs_seeds_and_controls_fdr():
    result = summarize(
        task_name="toy",
        task_kind="segmentation",
        licence="synthetic",
        licence_note="generated",
        bands=("red",),
        description="toy",
        observations=_panel(),
        metric="iou",
        seeds=tuple(range(5)),
        alpha=0.05,
        margin=0.01,
    )
    by_arm = {row["arm"]: row for row in result.rows}
    assert result.selected_baseline == "index"
    good = by_arm["good"]
    assert good["wilcoxon_p_greater"] == pytest.approx(1 / 32)
    assert good["wilcoxon_p_two_sided"] == pytest.approx(2 / 32)
    assert good["headline_two_thirds"] is True
    assert good["seeds_beating_best_on_seed"] == 5
    assert good["fdr_p"] == pytest.approx(0.0625)
    assert good["fdr_reject"] is False
    assert good["routed"] is True
    assert good["permutation_p_greater"] == pytest.approx(1 / 32)
    assert good["delta_ci_low"] == pytest.approx(0.30)
    assert good["delta_ci_high"] == pytest.approx(0.30)
    assert by_arm["bad"]["headline_two_thirds"] is False
    assert by_arm["bad"]["wilcoxon_p_greater"] == pytest.approx(1.0)
    assert by_arm["index"]["headline_two_thirds"] is None
    assert by_arm["index"]["delta_mean"] == pytest.approx(0.0)
    assert "reference spatial hook" in result.text() or "good" in result.text()


def test_baseline_is_chosen_on_validation_not_test():
    observations = []
    for seed in range(3):
        observations.append(_observation("index", "baseline", seed, test=0.10, val=0.90, cost=1.0))
        observations.append(_observation("rf", "baseline", seed, test=0.95, val=0.20, cost=2.0))
        observations.append(_observation("model", "model", seed, test=0.50, val=0.50, cost=5.0))
    result = summarize(
        task_name="toy",
        task_kind="segmentation",
        licence="synthetic",
        licence_note="generated",
        bands=("red",),
        description="toy",
        observations=observations,
        metric="iou",
        seeds=(0, 1, 2),
        alpha=0.05,
        margin=0.01,
    )
    assert result.selected_baseline == "index"
    model = next(row for row in result.rows if row["arm"] == "model")
    assert model["selected_baseline"] == "index"


def test_collapsed_model_loses_the_headline_even_when_scores_are_high():
    observations = []
    for seed in range(3):
        observations.append(_observation("index", "baseline", seed, 0.2, 0.2, 1.0))
        observations.append(
            _observation("model", "model", seed, 0.9, 0.9, 5.0, collapsed=True)
        )
    result = summarize(
        task_name="toy",
        task_kind="segmentation",
        licence="synthetic",
        licence_note="generated",
        bands=("red",),
        description="toy",
        observations=observations,
        metric="iou",
        seeds=(0, 1, 2),
        alpha=0.05,
        margin=0.01,
    )
    model = next(row for row in result.rows if row["arm"] == "model")
    assert model["headline_two_thirds"] is False
    assert model["collapsed"] is True
    assert result.routing["routed_arm"] == "index"


def test_runner_shares_test_tiles_and_keeps_index_ahead_of_constants():
    task = synthetic_segmentation()
    result = run(
        task,
        [
            SpectralIndexArm(),
            ConstantArm(0.0, "all-negative"),
            ConstantArm(1.0, "all-positive"),
        ],
        seeds=(0, 1),
        metric="iou",
    )
    by_seed: dict[int, set[tuple[str, ...]]] = {}
    for record in result.per_seed:
        by_seed.setdefault(record["seed"], set()).add(tuple(record["test_ids"]))
    for ids in by_seed.values():
        assert len(ids) == 1
    scores = {row["arm"]: row["mean"] for row in result.rows}
    assert scores["index"] > 0.95
    assert scores["index"] > scores["all-negative"]
    assert scores["index"] > scores["all-positive"]
    assert all(row["collapsed"] is False for row in result.rows)
    assert "not benchmark evidence" in result.text()


def test_runner_is_deterministic_on_metrics():
    task = synthetic_segmentation()

    def once():
        return run(
            task,
            [SpectralIndexArm()],
            seeds=(0, 1),
        )

    first = once()
    second = once()
    assert [row["mean"] for row in first.rows] == [row["mean"] for row in second.rows]
    assert first.routing["routed_arm"] == second.routing["routed_arm"]


def test_collapse_can_abort_the_run():
    task = synthetic_segmentation()
    hook = CallableArm(score_fn=lambda batch: np.zeros(batch.labels.shape), name="dead")
    with pytest.raises(CollapseError, match="dead"):
        run(task, [hook, SpectralIndexArm()], seeds=(0,), on_collapse="raise")


def test_run_rejects_duplicate_seeds_and_arm_names():
    task = synthetic_segmentation()
    with pytest.raises(ValueError, match="unique"):
        run(task, [SpectralIndexArm()], seeds=(1, 1))
    with pytest.raises(ValueError, match="unique"):
        run(task, [SpectralIndexArm(), SpectralIndexArm()], seeds=(0,))


def test_unet_hook_is_fit_on_train_ids_only():
    task = synthetic_segmentation()
    expected = task.split(2)
    seen = {}

    def fit_fn(batch, seed):
        seen["ids"] = batch.ids
        seen["seed"] = seed

    hook = CallableArm(
        score_fn=lambda batch: batch.images[..., 3],
        fit_fn=fit_fn,
        name="hook",
    )
    run(task, [hook, SpectralIndexArm()], seeds=(2,), on_collapse="flag")
    assert seen["seed"] == 2
    assert seen["ids"] == expected.train.ids
    assert set(seen["ids"]).isdisjoint(expected.test.ids)
