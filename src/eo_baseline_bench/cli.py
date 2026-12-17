"""Command line: ``ebb run`` and ``ebb board build``."""

from __future__ import annotations

import argparse
import sys

from eo_baseline_bench import __version__
from eo_baseline_bench.board import build_board
from eo_baseline_bench.catalog import make_arm
from eo_baseline_bench.data import resolve_task
from eo_baseline_bench.guard import CollapseError
from eo_baseline_bench.runner import run, write_results


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and return a process status code."""

    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "board":
            return _board(args)
    except (CollapseError, FileNotFoundError, ImportError, ValueError) as exc:
        print(f"ebb: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, CollapseError) else 1
    parser.error(f"unknown command {args.command!r}")
    return 2


def _run(args: argparse.Namespace) -> int:
    task = resolve_task(args.task)
    names = [part.strip() for part in args.arms.split(",") if part.strip()]
    if not names:
        raise ValueError("--arms did not list any arm")
    arms = [make_arm(name) for name in names]
    if task.manifest.kind != "change" and any(arm.name == "persistence" for arm in arms):
        print(
            "ebb: persistence predicts no change; this task is not a change task",
            file=sys.stderr,
        )
    seeds = tuple(range(args.seeds))
    result = run(
        task,
        arms,
        seeds=seeds,
        metric=args.metric,
        on_collapse=args.on_collapse,
        alpha=args.alpha,
        margin=args.margin,
        batch_size=args.batch_size,
    )
    for record in result.per_seed:
        if record["collapsed"]:
            print(
                f"COLLAPSE {record['arm']} seed {record['seed']}: {record['collapse_reason']}",
                file=sys.stderr,
            )
    manifest = write_results(result, args.out)
    print(result.text())
    print(f"wrote {args.out} (parquet={manifest.get('parquet')})")
    return 0


def _board(args: argparse.Namespace) -> int:
    if args.board_command != "build":
        raise ValueError("board requires the 'build' subcommand")
    page = build_board(args.results, args.out)
    print(f"wrote {page}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ebb",
        description="Baseline-first Earth observation evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"eo-baseline-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="Evaluate arms on one task")
    run_parser.add_argument(
        "--task",
        required=True,
        help=(
            "Smoke fixture (synthetic-seg, synthetic-spatial, synthetic-change) "
            "or a path to an .npz file or chip directory"
        ),
    )
    run_parser.add_argument(
        "--arms",
        required=True,
        help=(
            "Comma-separated names: index, logistic, ridge, rf, unet, "
            "all-negative, all-positive, persistence"
        ),
    )
    run_parser.add_argument("--seeds", type=int, default=5, help="Number of seeds: 0 .. n-1")
    run_parser.add_argument("--metric", default="iou", choices=("iou", "f1", "accuracy"))
    run_parser.add_argument("--out", default="results", help="Directory for the result tables")
    run_parser.add_argument("--alpha", type=float, default=0.05, help="FDR level")
    run_parser.add_argument("--margin", type=float, default=0.01, help="Validation margin for routing")
    run_parser.add_argument("--on-collapse", default="flag", choices=("flag", "raise"))
    run_parser.add_argument("--batch-size", type=int, default=4)

    board_parser = sub.add_parser("board", help="Build the static leaderboard")
    board_sub = board_parser.add_subparsers(dest="board_command", required=True)
    build_parser = board_sub.add_parser("build", help="Write a one-page HTML board from a results directory")
    build_parser.add_argument("results", help="Directory that contains summary.json")
    build_parser.add_argument("--out", required=True, help="Directory for index.html")
    return parser
