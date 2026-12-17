"""Result files, the static board, and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eo_baseline_bench.arms import SpectralIndexArm
from eo_baseline_bench.board import build_board, render_html
from eo_baseline_bench.cli import main
from eo_baseline_bench.runner import run, write_results
from eo_baseline_bench.tasks import synthetic_segmentation


def test_results_round_trip_and_board_escapes_markup(tmp_path: Path):
    task = synthetic_segmentation()
    result = run(task, [SpectralIndexArm()], seeds=(0,))
    result.rows[0]["arm"] = "<script>"
    manifest = write_results(result, tmp_path / "results")
    summary = json.loads((tmp_path / "results" / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == 1
    assert summary["licence"] == "synthetic"
    assert summary["rows"][0]["mean"] == pytest.approx(result.rows[0]["mean"])
    assert (tmp_path / "results" / "summary.csv").is_file()
    assert (tmp_path / "results" / "per_seed.jsonl").is_file()
    assert manifest["parquet"] in (None, "per_seed.parquet")
    page = build_board(tmp_path / "results", tmp_path / "site")
    html = page.read_text(encoding="utf-8")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert "parsariahi.com" in html
    assert "synthetic" in html
    assert "not benchmark evidence" in html
    report = (tmp_path / "results" / "report.md").read_text(encoding="utf-8")
    assert "not benchmark evidence" in report
    assert "permutation" in report


def test_board_rejects_a_missing_summary(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_board(tmp_path, tmp_path / "site")


def test_render_marks_the_routed_row():
    html = render_html(
        {
            "schema_version": 1,
            "task": "synthetic-seg",
            "metric": "iou",
            "seeds": [0],
            "selected_baseline": "index",
            "licence": "synthetic",
            "licence_note": "generated",
            "routing": {"routed_arm": "index", "reason": "lowest declared cost"},
            "rows": [
                {
                    "arm": "index",
                    "kind": "baseline",
                    "mean": 1.0,
                    "std": 0.0,
                    "val_mean": 1.0,
                    "seeds_beating_best_on_seed": 0,
                    "n_seeds": 1,
                    "headline_two_thirds": None,
                    "wilcoxon_p_greater": None,
                    "fdr_p": None,
                    "collapsed": False,
                    "predict_ms_per_tile": 0.1,
                    "cost": 1,
                    "routed": True,
                }
            ],
        }
    )
    assert 'class="routed"' in html


def test_cli_smoke_and_unknown_names(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "results"
    site = tmp_path / "site"
    status = main(
        [
            "run",
            "--task",
            "synthetic-seg",
            "--arms",
            "index,logistic,rf",
            "--seeds",
            "2",
            "--out",
            str(out),
        ]
    )
    assert status == 0
    assert (out / "summary.json").is_file()
    assert (out / "report.md").is_file()
    captured = capsys.readouterr()
    assert "selected baseline" in captured.out
    assert "not benchmark evidence" in captured.out
    status = main(["board", "build", str(out), "--out", str(site)])
    assert status == 0
    assert (site / "index.html").is_file()
    assert main(["run", "--task", "missing", "--arms", "index"]) == 1
    assert main(["run", "--task", "synthetic-seg", "--arms", "nope"]) == 1


def test_help_exits_cleanly():
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0


def test_dead_model_cli_returns_two(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # The packaged arms on the synthetic task are not degenerate. A direct
    # collapse exit is covered in the library tests; the CLI maps it to status 2.
    from eo_baseline_bench import cli as cli_module
    from eo_baseline_bench.guard import CollapseError

    def explode(*_args, **_kwargs):
        raise CollapseError("boom")

    monkeypatch.setattr(cli_module, "run", explode)
    status = main(
        ["run", "--task", "synthetic-seg", "--arms", "index", "--out", str(tmp_path), "--seeds", "1"]
    )
    assert status == 2
