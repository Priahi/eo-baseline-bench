"""Multi-seed runner, routing, and result files.

Protocol for every seed:
  1. Draw one split and reuse it for every arm.
  2. ``fit`` on train, ``select`` on validation, score the test split once.
  3. Run the collapse guard on validation predictions. Baselines are exempt.
  4. After all seeds, pick the baseline with the best mean validation score.
  5. Pair each model with that baseline on test and run a one-sided Wilcoxon
     test. Benjamini-Hochberg adjusts those p-values across the model arms.
  6. Route to the cheapest arm whose validation mean sits within ``margin``
     of the best validation mean. Collapsed arms are not eligible.

The two-thirds headline is descriptive: a model clears it when its test score
strictly beats the best baseline on that same seed for at least two thirds of
the seeds, and the arm did not collapse. It is not a p-value.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from eo_baseline_bench.arms import Arm
from eo_baseline_bench.guard import CollapseConfig, CollapseError, CollapseGuard, GuardReport
from eo_baseline_bench.metrics import METRICS
from eo_baseline_bench.optional import optional_module
from eo_baseline_bench.stats import (
    BootstrapCI,
    PermutationResult,
    benjamini_hochberg,
    bootstrap_mean_ci,
    paired_permutation,
    paired_wilcoxon,
)
from eo_baseline_bench.tasks import Task

pa = optional_module("pyarrow")
pq = optional_module("pyarrow.parquet")

SCHEMA_VERSION = 1

SUMMARY_FIELDS = (
    "task",
    "arm",
    "kind",
    "implementation",
    "cost",
    "metric",
    "mean",
    "std",
    "val_mean",
    "selected_baseline",
    "delta_mean",
    "delta_ci_low",
    "delta_ci_high",
    "seeds_beating_selected",
    "seeds_beating_best_on_seed",
    "n_seeds",
    "headline_two_thirds",
    "wilcoxon_w",
    "wilcoxon_p_greater",
    "permutation_p_greater",
    "wilcoxon_p_two_sided",
    "wilcoxon_method",
    "wilcoxon_n",
    "fdr_p",
    "fdr_reject",
    "collapsed",
    "collapse_reason",
    "entropy",
    "positive_rate",
    "predict_ms_per_tile",
    "fit_seconds",
    "routed",
)


@dataclass
class Observation:
    """One arm on one seed."""

    arm: str
    kind: str
    implementation: str
    cost: float
    seed: int
    test_metric: float
    val_metric: float
    collapsed: bool
    collapse_reason: str
    predict_ms_per_tile: float
    fit_seconds: float
    entropy: float
    positive_rate: float
    class_prior: float
    test_ids: tuple[str, ...]


@dataclass
class RunResult:
    """Aggregated comparison for a single task."""

    task: str
    task_kind: str
    licence: str
    licence_note: str
    bands: tuple[str, ...]
    description: str
    task_role: str
    metric: str
    seeds: tuple[int, ...]
    alpha: float
    margin: float
    selected_baseline: str | None
    rows: list[dict]
    per_seed: list[dict]
    routing: dict

    def text(self) -> str:
        return format_summary(self)


def run(
    task: Task,
    arms: Sequence[Arm],
    seeds: tuple[int, ...] | list[int] = (0, 1, 2, 3, 4),
    metric: str = "iou",
    on_collapse: str = "flag",
    alpha: float = 0.05,
    margin: float = 0.01,
    batch_size: int = 4,
    guard_config: CollapseConfig | None = None,
    n_boot: int = 2000,
    n_perm: int = 9999,
) -> RunResult:
    """Evaluate ``arms`` on ``task`` over ``seeds`` and summarise the comparisons."""

    seed_list = _validate_run(arms, seeds, metric, on_collapse, alpha, margin, batch_size)
    if n_boot < 1 or n_perm < 1:
        raise ValueError("n_boot and n_perm must be positive")
    score_fn = METRICS[metric]
    guard = CollapseGuard(guard_config, batch_size=batch_size)
    observations: list[Observation] = []
    for seed in seed_list:
        split = task.split(seed)
        seen_ids: tuple[str, ...] | None = None
        for arm in arms:
            arm.reset()
            started = perf_counter()
            arm.fit(split.train, seed)
            arm.select(split.val, metric)
            fit_seconds = perf_counter() - started
            hard_val = arm.predict(split.val)
            soft_val = arm.predict_proba(split.val)
            report = guard.assess(
                hard_val,
                soft_val,
                split.val.labels,
                scores_are_probabilities=bool(arm.scores_are_probabilities),
            )
            if arm.kind == "baseline":
                report = _exempt(report)
            elif report.collapsed and on_collapse == "raise":
                raise CollapseError(
                    f"{arm.name} collapsed on seed {seed}: {report.reason}"
                )
            timed = perf_counter()
            hard_test = arm.predict(split.test)
            predict_seconds = perf_counter() - timed
            test_ids = tuple(split.test.ids)
            if seen_ids is None:
                seen_ids = test_ids
            elif test_ids != seen_ids:
                raise RuntimeError("arms on the same seed saw different test tiles")
            observations.append(
                Observation(
                    arm=arm.name,
                    kind=arm.kind,
                    implementation=arm.implementation,
                    cost=float(arm.cost),
                    seed=int(seed),
                    test_metric=float(score_fn(split.test.labels, hard_test)),
                    val_metric=float(score_fn(split.val.labels, hard_val)),
                    collapsed=bool(report.collapsed),
                    collapse_reason=report.reason,
                    predict_ms_per_tile=float(predict_seconds * 1000.0 / max(split.test.n, 1)),
                    fit_seconds=float(fit_seconds),
                    entropy=float(report.entropy),
                    positive_rate=float(report.positive_rate),
                    class_prior=float(report.class_prior),
                    test_ids=test_ids,
                )
            )
    return summarize(
        task_name=task.name,
        task_kind=task.manifest.kind,
        licence=task.manifest.licence,
        licence_note=task.manifest.licence_note,
        bands=task.manifest.bands,
        description=task.manifest.description,
        observations=observations,
        metric=metric,
        seeds=tuple(seed_list),
        alpha=alpha,
        margin=margin,
        task_role=task.manifest.role,
        n_boot=n_boot,
        n_perm=n_perm,
    )


def summarize(
    *,
    task_name: str,
    task_kind: str,
    licence: str,
    licence_note: str,
    bands: tuple[str, ...],
    description: str,
    observations: list[Observation],
    metric: str,
    seeds: tuple[int, ...],
    alpha: float,
    margin: float,
    task_role: str = "dataset",
    n_boot: int = 2000,
    n_perm: int = 9999,
) -> RunResult:
    """Turn per-seed observations into the comparison and routing tables."""

    if not observations:
        raise ValueError("summarize needs at least one observation")
    grouped, arm_order = _group(observations)
    for name in arm_order:
        have = {item.seed for item in grouped[name]}
        if have != set(seeds):
            raise ValueError(f"arm {name} is missing seeds {sorted(set(seeds) - have)}")
    indexed = {name: {item.seed: item for item in grouped[name]} for name in arm_order}
    baselines = [name for name in arm_order if grouped[name][0].kind == "baseline"]
    val_mean = {name: _mean([item.val_metric for item in grouped[name]]) for name in arm_order}
    selected = _select_baseline(baselines, val_mean, grouped)
    best_on_seed = _best_baseline_on_seed(baselines, indexed, seeds)

    wilcoxon = {}
    permutation: dict[str, PermutationResult] = {}
    intervals: dict[str, BootstrapCI] = {}
    p_values: list[float | None] = []
    tested: list[str] = []
    for name in arm_order:
        if grouped[name][0].kind != "model" or selected is None:
            continue
        arm_scores = np.array(
            [indexed[name][seed].test_metric for seed in seeds],
            dtype=np.float64,
        )
        base_scores = np.array(
            [indexed[selected][seed].test_metric for seed in seeds],
            dtype=np.float64,
        )
        wilcoxon[name] = paired_wilcoxon(arm_scores, base_scores)
        permutation[name] = paired_permutation(arm_scores, base_scores, n_perm=n_perm, seed=0)
        intervals[name] = bootstrap_mean_ci(arm_scores - base_scores, n_boot=n_boot, seed=0)
        p_values.append(wilcoxon[name].p_greater)
        tested.append(name)
    reject, adjusted = benjamini_hochberg(p_values, alpha)
    fdr = {name: (flag, q_value) for name, flag, q_value in zip(tested, reject, adjusted, strict=True)}

    collapsed = {name: any(item.collapsed for item in grouped[name]) for name in arm_order}
    costs = {name: grouped[name][0].cost for name in arm_order}
    routing = route_arms(val_mean, costs, collapsed, margin, arm_order)

    rows: list[dict] = []
    for name in arm_order:
        items = [indexed[name][seed] for seed in seeds]
        test_scores = [item.test_metric for item in items]
        mean, std = _mean_std(test_scores)
        if selected is None:
            delta_mean = None
            beating_selected = 0
        else:
            deltas = [
                indexed[name][seed].test_metric - indexed[selected][seed].test_metric for seed in seeds
            ]
            delta_mean = float(np.mean(deltas))
            beating_selected = int(sum(delta > 0.0 for delta in deltas))
        if best_on_seed is None:
            beating_best = 0
        else:
            beating_best = int(
                sum(
                    indexed[name][seed].test_metric > best_on_seed[seed]
                    for seed in seeds
                )
            )
        kind = items[0].kind
        arm_collapsed = collapsed[name]
        if kind != "model":
            headline = None
        elif selected is None or arm_collapsed:
            headline = False
        else:
            headline = bool(beating_best * 3 >= len(seeds) * 2)
        test = wilcoxon.get(name)
        perm = permutation.get(name)
        interval = intervals.get(name)
        fdr_flag, fdr_p = fdr.get(name, (None, None))
        reason = next((item.collapse_reason for item in items if item.collapsed), items[0].collapse_reason)
        rows.append(
            {
                "task": task_name,
                "arm": name,
                "kind": kind,
                "implementation": items[0].implementation,
                "cost": items[0].cost,
                "metric": metric,
                "mean": mean,
                "std": std,
                "val_mean": val_mean[name],
                "selected_baseline": selected,
                "delta_mean": delta_mean,
                "delta_ci_low": None if interval is None else interval.low,
                "delta_ci_high": None if interval is None else interval.high,
                "seeds_beating_selected": beating_selected,
                "seeds_beating_best_on_seed": beating_best,
                "n_seeds": len(seeds),
                "headline_two_thirds": headline,
                "wilcoxon_w": None if test is None else test.statistic,
                "wilcoxon_p_greater": None if test is None else test.p_greater,
                "permutation_p_greater": None if perm is None else perm.p_greater,
                "wilcoxon_p_two_sided": None if test is None else test.p_two_sided,
                "wilcoxon_method": None if test is None else test.method,
                "wilcoxon_n": None if test is None else test.n,
                "fdr_p": fdr_p,
                "fdr_reject": fdr_flag,
                "collapsed": arm_collapsed,
                "collapse_reason": reason,
                "entropy": _mean([item.entropy for item in items]),
                "positive_rate": _mean([item.positive_rate for item in items]),
                "predict_ms_per_tile": _mean([item.predict_ms_per_tile for item in items]),
                "fit_seconds": _mean([item.fit_seconds for item in items]),
                "routed": routing["routed_arm"] == name,
            }
        )
    per_seed = [_observation_record(task_name, metric, item) for item in observations]
    return RunResult(
        task=task_name,
        task_kind=task_kind,
        licence=licence,
        licence_note=licence_note,
        bands=bands,
        description=description,
        task_role=task_role,
        metric=metric,
        seeds=seeds,
        alpha=alpha,
        margin=margin,
        selected_baseline=selected,
        rows=rows,
        per_seed=per_seed,
        routing=routing,
    )


def route_arms(
    val_means: dict[str, float],
    costs: dict[str, float],
    collapsed: dict[str, bool],
    margin: float,
    arm_order: list[str],
) -> dict:
    """Pick the cheapest non-collapsed arm within ``margin`` of the best validation mean."""

    eligible = [name for name in arm_order if not collapsed.get(name, False)]
    if not eligible:
        return {
            "routed_arm": None,
            "reason": "every arm collapsed",
            "best_val_arm": None,
            "best_val_mean": None,
            "margin": margin,
            "candidates": [],
        }
    best_val = max(val_means[name] for name in eligible)
    pool = [name for name in eligible if val_means[name] >= best_val - margin]
    chosen = min(pool, key=lambda name: (costs[name], -val_means[name], name))
    best_arm = min(eligible, key=lambda name: (-val_means[name], costs[name], name))
    return {
        "routed_arm": chosen,
        "reason": "lowest declared cost within the validation margin of the best score",
        "best_val_arm": best_arm,
        "best_val_mean": best_val,
        "margin": margin,
        "candidates": pool,
    }


def write_results(result: RunResult, out_dir: str | Path) -> dict[str, Any]:
    """Write JSON, CSV, Markdown, and Parquet (when pyarrow is installed)."""

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    payload = _payload(result)
    (destination / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (destination / "routing.json").write_text(
        json.dumps(_jsonable(result.routing), indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "package_version": _installed_version(),
        "task": result.task,
        "task_kind": result.task_kind,
        "licence": result.licence,
        "licence_note": result.licence_note,
        "bands": list(result.bands),
        "description": result.description,
        "role": result.task_role,
        "metric": result.metric,
        "seeds": list(result.seeds),
        "alpha": result.alpha,
        "margin": result.margin,
        "selected_baseline": result.selected_baseline,
    }
    per_seed_path = destination / "per_seed.jsonl"
    with per_seed_path.open("w", encoding="utf-8") as handle:
        for record in result.per_seed:
            handle.write(json.dumps(_jsonable(record)) + "\n")
    _write_csv(destination / "summary.csv", result.rows)
    parquet_name = None
    if pa is not None and pq is not None:
        flat = []
        for record in result.per_seed:
            copied = dict(record)
            copied["test_ids"] = ",".join(copied["test_ids"])
            flat.append(_jsonable(copied))
        table = pa.Table.from_pylist(flat)
        pq.write_table(table, destination / "per_seed.parquet")
        parquet_name = "per_seed.parquet"
    manifest["parquet"] = parquet_name
    manifest["role"] = result.task_role
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (destination / "report.md").write_text(format_markdown(result) + "\n", encoding="utf-8")
    return manifest


def format_summary(result: RunResult) -> str:
    """Plain-text table for the CLI."""

    headers = (
        "arm",
        "kind",
        "test_mean",
        "std",
        "delta",
        "ci",
        "headline",
        "wilcoxon_p",
        "perm_p",
        "fdr_p",
        "collapsed",
        "ms/tile",
        "routed",
    )
    rendered = []
    for row in result.rows:
        rendered.append(
            (
                str(row["arm"]),
                str(row["kind"]),
                _fmt(row["mean"]),
                _fmt(row["std"]),
                _fmt(row["delta_mean"]),
                _fmt_ci(row.get("delta_ci_low"), row.get("delta_ci_high")),
                _fmt_headline(row["headline_two_thirds"]),
                _fmt_p(row["wilcoxon_p_greater"]),
                _fmt_p(row.get("permutation_p_greater")),
                _fmt_p(row["fdr_p"]),
                "yes" if row["collapsed"] else "no",
                _fmt(row["predict_ms_per_tile"]),
                "yes" if row["routed"] else "",
            )
        )
    widths = [len(header) for header in headers]
    for values in rendered:
        for index, value in enumerate(values):
            widths[index] = max(widths[index], len(value))
    lines = [
        f"task {result.task}  metric {result.metric}  seeds {list(result.seeds)}",
        f"selected baseline: {result.selected_baseline}",
        "  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)),
        "  ".join("-" * width for width in widths),
    ]
    for values in rendered:
        lines.append("  ".join(value.ljust(widths[index]) for index, value in enumerate(values)))
    routed = result.routing.get("routed_arm")
    lines.append(f"routed: {routed}  ({result.routing.get('reason')})")
    lines.extend(_result_notes(result))
    return "\n".join(lines)


def format_markdown(result: RunResult) -> str:
    """Markdown report with the paired tests and the bootstrap interval."""

    lines = [
        "# eo-baseline-bench report",
        "",
        f"Task: `{result.task}`",
        f"Role: `{result.task_role}`",
        f"Metric: `{result.metric}`",
        f"Seeds: `{list(result.seeds)}`",
        f"Selected baseline: `{result.selected_baseline}`",
        f"Routed arm: `{result.routing.get('routed_arm')}`",
        "",
    ]
    if result.task_role == "fixture":
        lines.append(
            "This run used a synthetic smoke fixture. It is not benchmark evidence."
        )
        lines.append("")
    lines.extend(
        [
            "| arm | kind | test mean | delta | 95% CI | Wilcoxon p | permutation p | FDR p | routed |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
        ]
    )
    for row in result.rows:
        routed = "yes" if row["routed"] else ""
        lines.append(
            "| "
            + " | ".join(
                (
                    str(row["arm"]),
                    str(row["kind"]),
                    _fmt(row["mean"]),
                    _fmt(row["delta_mean"]),
                    _fmt_ci(row.get("delta_ci_low"), row.get("delta_ci_high")),
                    _fmt_p(row["wilcoxon_p_greater"]),
                    _fmt_p(row.get("permutation_p_greater")),
                    _fmt_p(row["fdr_p"]),
                    routed,
                )
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "The selected baseline is the non-collapsed baseline with the best mean validation score.",
            "Test scores do not choose it. The Wilcoxon p-value is one-sided, for a positive shift,",
            "and Benjamini-Hochberg is applied to that family only. The permutation p-value is a",
            "paired sign-flip test and is not a second FDR family. The interval is a percentile",
            "bootstrap of the mean paired difference (model minus the selected baseline).",
            "",
            f"Licence: {result.licence}. {result.licence_note}",
        ]
    )
    return "\n".join(lines)


def _result_notes(result: RunResult) -> list[str]:
    if result.task_role != "fixture":
        return []
    return ["note: this task is a synthetic smoke fixture. It is not benchmark evidence."]


def _validate_run(
    arms: Sequence[Arm],
    seeds: Sequence[int],
    metric: str,
    on_collapse: str,
    alpha: float,
    margin: float,
    batch_size: int,
) -> list[int]:
    if metric not in METRICS:
        known = ", ".join(sorted(METRICS))
        raise ValueError(f"unknown metric {metric!r}; known metrics: {known}")
    if on_collapse not in ("flag", "raise"):
        raise ValueError("on_collapse must be 'flag' or 'raise'")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if margin < 0.0:
        raise ValueError("margin must be >= 0")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not arms:
        raise ValueError("run needs at least one arm")
    names = [arm.name for arm in arms]
    if len(names) != len(set(names)):
        raise ValueError("arm names must be unique")
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("run needs at least one seed")
    if len(seed_list) != len(set(seed_list)):
        raise ValueError("seeds must be unique")
    return seed_list


def _exempt(report: GuardReport) -> GuardReport:
    return GuardReport(
        collapsed=False,
        reason="baseline-exempt",
        entropy=report.entropy,
        positive_rate=report.positive_rate,
        class_prior=report.class_prior,
        n_batches=report.n_batches,
        n_collapsed_batches=report.n_collapsed_batches,
    )


def _group(observations: list[Observation]) -> tuple[dict[str, list[Observation]], list[str]]:
    grouped: dict[str, list[Observation]] = {}
    order: list[str] = []
    for item in observations:
        if item.arm not in grouped:
            grouped[item.arm] = []
            order.append(item.arm)
        grouped[item.arm].append(item)
    return grouped, order


def _select_baseline(
    baselines: list[str],
    val_mean: dict[str, float],
    grouped: dict[str, list[Observation]],
) -> str | None:
    if not baselines:
        return None
    return min(baselines, key=lambda name: (-val_mean[name], grouped[name][0].cost, name))


def _best_baseline_on_seed(
    baselines: list[str],
    indexed: dict[str, dict[int, Observation]],
    seeds: tuple[int, ...],
) -> dict[int, float] | None:
    if not baselines:
        return None
    best: dict[int, float] = {}
    for seed in seeds:
        best[seed] = max(indexed[name][seed].test_metric for name in baselines)
    return best


def _observation_record(task_name: str, metric: str, item: Observation) -> dict[str, Any]:
    return {
        "task": task_name,
        "metric": metric,
        "arm": item.arm,
        "kind": item.kind,
        "implementation": item.implementation,
        "cost": item.cost,
        "seed": item.seed,
        "test_metric": item.test_metric,
        "val_metric": item.val_metric,
        "collapsed": item.collapsed,
        "collapse_reason": item.collapse_reason,
        "predict_ms_per_tile": item.predict_ms_per_tile,
        "fit_seconds": item.fit_seconds,
        "entropy": item.entropy,
        "positive_rate": item.positive_rate,
        "class_prior": item.class_prior,
        "test_ids": list(item.test_ids),
    }


def _payload(result: RunResult) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "package_version": _installed_version(),
        "task": result.task,
        "task_kind": result.task_kind,
        "licence": result.licence,
        "licence_note": result.licence_note,
        "bands": list(result.bands),
        "description": result.description,
        "role": result.task_role,
        "metric": result.metric,
        "seeds": list(result.seeds),
        "alpha": result.alpha,
        "margin": result.margin,
        "selected_baseline": result.selected_baseline,
        "routing": _jsonable(result.routing),
        "rows": _jsonable(result.rows),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in SUMMARY_FIELDS})


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".10g")
    return value


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    raise TypeError(f"cannot serialize {type(value)!r}")


def _installed_version() -> str:
    try:
        return package_version("eo-baseline-bench")
    except PackageNotFoundError:
        return "0.1.0"


def _mean(values: list[float]) -> float:
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    mean = float(array.mean())
    if array.size < 2:
        return mean, 0.0
    return mean, float(array.std(ddof=1))


def _fmt(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.4f}"


def _fmt_p(value: Any) -> str:
    if value is None:
        return ""
    return f"{float(value):.4g}"


def _fmt_ci(low: Any, high: Any) -> str:
    if low is None or high is None:
        return ""
    return f"[{float(low):.4f}, {float(high):.4f}]"


def _fmt_headline(value: Any) -> str:
    if value is None:
        return ""
    return "yes" if value else "no"
