"""Static one-page leaderboard.

The page is a single HTML file. It reads ``summary.json`` written by
``write_results`` and does not fetch anything else.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from eo_baseline_bench.runner import SCHEMA_VERSION


def build_board(results: str | Path, out_dir: str | Path) -> Path:
    """Write ``index.html`` from ``results/summary.json``."""

    source = Path(results)
    summary_path = source / "summary.json" if source.is_dir() else source
    if not summary_path.is_file():
        raise FileNotFoundError(f"no summary.json at {summary_path}")
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(
            f"summary schema {payload.get('schema_version')!r} is not supported "
            f"(expected {SCHEMA_VERSION})"
        )
    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    page = destination / "index.html"
    page.write_text(render_html(payload), encoding="utf-8")
    return page


def render_html(payload: dict[str, Any]) -> str:
    """Render a summary payload. Arm names are escaped."""

    rows = payload.get("rows") or []
    routing = payload.get("routing") or {}
    title = "eo-baseline-bench"
    task = _esc(payload.get("task", ""))
    metric = _esc(payload.get("metric", ""))
    seeds = _esc(payload.get("seeds", []))
    baseline = _esc(payload.get("selected_baseline"))
    routed = _esc(routing.get("routed_arm"))
    reason = _esc(routing.get("reason", ""))
    licence = _esc(payload.get("licence", ""))
    licence_note = _esc(payload.get("licence_note", ""))
    fixture = ""
    if payload.get("role") == "fixture":
        fixture = "<p>This run used a synthetic smoke fixture. It is not benchmark evidence.</p>"
    body_rows = "\n".join(_row_html(row) for row in rows)
    footer_two_thirds = (
        "The two-thirds column is descriptive. The test score strictly beat the best "
        "baseline on that seed for at least two thirds of the seeds, and the arm did not collapse."
    )
    footer_tests = (
        "The Wilcoxon column is a one-sided paired signed-rank test against the baseline "
        "chosen on validation. FDR is Benjamini-Hochberg across those Wilcoxon p-values. "
        "The permutation column is a paired sign-flip test and is not a second FDR family. "
        "Delta CI is a percentile bootstrap of the mean paired difference. "
        "Routing uses validation means only."
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · {task}</title>
<style>
  :root {{
    color-scheme: light;
    --ink: #1c1915;
    --muted: #5c564c;
    --line: #d9d1c3;
    --paper: #f6f3ec;
    --card: #fffdf8;
    --pass: #0f6e56;
    --fail: #8c2f2f;
    --mark: #efe6cf;
  }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Iowan Old Style", Palatino, Georgia, serif;
    line-height: 1.45;
  }}
  main {{
    max-width: 1100px;
    margin: 0 auto;
    padding: 2.5rem 1.25rem 4rem;
  }}
  h1 {{
    font-size: 2rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin: 0 0 0.25rem;
  }}
  p {{ margin: 0.4rem 0; }}
  a {{ color: var(--pass); }}
  .lede {{ font-size: 1.15rem; max-width: 42rem; }}
  .meta {{ color: var(--muted); font-family: ui-sans-serif, sans-serif; font-size: 0.92rem; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--card);
    margin-top: 1.5rem;
    font-variant-numeric: tabular-nums;
    font-family: ui-sans-serif, sans-serif;
    font-size: 0.92rem;
  }}
  th, td {{
    text-align: left;
    padding: 0.55rem 0.6rem;
    border-bottom: 1px solid var(--line);
    vertical-align: top;
  }}
  th {{ font-size: 0.75rem; letter-spacing: 0.04em; text-transform: uppercase; color: var(--muted); }}
  tr.routed {{ background: var(--mark); }}
  .yes {{ color: var(--pass); font-weight: 600; }}
  .no {{ color: var(--fail); }}
  footer {{ margin-top: 1.5rem; color: var(--muted); font-size: 0.92rem; max-width: 46rem; }}
</style>
</head>
<body>
<main>
  <h1>eo-baseline-bench</h1>
  <p class="lede">Every model is scored against the cheap baselines on the same tiles,
  over the same seeds.</p>
  <p>Notes: <a href="https://parsariahi.com">parsariahi.com</a></p>
  {fixture}
  <p class="meta">Task {task} · metric {metric} · seeds {seeds} · validation-picked baseline {baseline}</p>
  <p class="meta">Routed arm {routed}. {reason}</p>
  <table>
    <thead>
      <tr>
        <th>Arm</th>
        <th>Kind</th>
        <th>Test mean</th>
        <th>Std</th>
        <th>Val mean</th>
        <th>Beats best baseline</th>
        <th>Two-thirds</th>
        <th>Wilcoxon p</th>
        <th>Permutation p</th>
        <th>Delta CI</th>
        <th>FDR p</th>
        <th>Collapsed</th>
        <th>ms/tile</th>
        <th>Cost</th>
      </tr>
    </thead>
    <tbody>
{body_rows}
    </tbody>
  </table>
  <footer>
    <p>{footer_two_thirds}</p>
    <p>{footer_tests}</p>
    <p>Licence recorded for this task: {licence}. {licence_note}</p>
  </footer>
</main>
</body>
</html>
"""


def _row_html(row: dict[str, Any]) -> str:
    routed = ' class="routed"' if row.get("routed") else ""
    beats = row.get("seeds_beating_best_on_seed")
    n_seeds = row.get("n_seeds")
    beat_text = "" if beats is None else f"{beats}/{n_seeds}"
    return (
        f"      <tr{routed}>"
        f"<td>{_esc(row.get('arm'))}</td>"
        f"<td>{_esc(row.get('kind'))}</td>"
        f"<td>{_num(row.get('mean'))}</td>"
        f"<td>{_num(row.get('std'))}</td>"
        f"<td>{_num(row.get('val_mean'))}</td>"
        f"<td>{_esc(beat_text)}</td>"
        f"<td>{_claim(row.get('headline_two_thirds'))}</td>"
        f"<td>{_num(row.get('wilcoxon_p_greater'), digits=4)}</td>"
        f"<td>{_num(row.get('permutation_p_greater'), digits=4)}</td>"
        f"<td>{_ci(row)}</td>"
        f"<td>{_num(row.get('fdr_p'), digits=4)}</td>"
        f"<td>{_failure(row.get('collapsed'))}</td>"
        f"<td>{_num(row.get('predict_ms_per_tile'))}</td>"
        f"<td>{_num(row.get('cost'), digits=0)}</td>"
        "</tr>"
    )


def _claim(value: Any) -> str:
    """Green when a model clears the two-thirds bar, red when it does not."""

    if value is None:
        return '<span class="meta">n/a</span>'
    if value:
        return '<span class="yes">yes</span>'
    return '<span class="no">no</span>'


def _failure(value: Any) -> str:
    """Red when the arm collapsed. A clean arm stays uncoloured."""

    if value is None:
        return '<span class="meta">n/a</span>'
    if value:
        return '<span class="no">yes</span>'
    return "no"


def _ci(row: dict[str, Any]) -> str:
    low = row.get("delta_ci_low")
    high = row.get("delta_ci_high")
    if low is None or high is None:
        return "n/a"
    return _esc(f"[{float(low):.3f}, {float(high):.3f}]")


def _num(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _esc(value)
    if digits == 0:
        return _esc(f"{number:.0f}")
    return _esc(f"{number:.{digits}f}")


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)
