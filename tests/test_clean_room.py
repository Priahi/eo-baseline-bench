"""The public tree stays free of internal names."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Pieces are joined so this file does not contain the banned strings it scans for.
_TERMS = (
    "geo" + "grade",
    "al" + "pyne",
    "terra" + "scope",
    "defense" + "scope",
    "trace" + "os",
    r"\b" + "sp" + r"arc\b",
    "detector" + r"\s*44",
    "atlas" + r"\s*t[1-6]",
)
BANNED = re.compile("|".join(_TERMS), re.IGNORECASE)
SKIP = {".git", ".pytest_cache", ".venv", "__pycache__", "results", "site", "dist", "build"}


def test_tree_has_no_internal_names():
    offenders = []
    for path in ROOT.rglob("*"):
        if any(part in SKIP or part.endswith(".egg-info") for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.suffix in {".png", ".parquet", ".pyc"}:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if BANNED.search(text):
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []


def test_readme_points_only_at_the_allowed_personal_site():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://parsariahi.com" in readme
    assert "github.com/Priahi/eo-baseline-bench" in readme
