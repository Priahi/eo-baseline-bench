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
    r"\b" + "at" + "las" + r"\b",
    r"\b" + "cas" + "cade" + r"\b",
    r"\b" + "vi" + "per" + r"\b",
    r"\b" + "plan" + "et" + r"\b",
    r"\b" + "sky" + "watch" + r"\b",
)
SKIP = {
    ".git",
    ".pytest_cache",
    ".venv",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "results",
    "site",
    "dist",
    "build",
}
BANNED = re.compile("|".join(_TERMS), re.IGNORECASE)
_EM_DASH = "\u2014"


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
    assert "smoke fixture" in readme
    assert "not benchmark evidence" in readme


def test_prose_and_comments_have_no_em_dash():
    paths = [
        ROOT / "README.md",
        ROOT / "SECURITY.md",
        ROOT / "CHANGELOG.md",
        ROOT / "CITATION.cff",
    ]
    paths.extend((ROOT / "src").rglob("*.py"))
    paths.extend((ROOT / "tests").rglob("*.py"))
    offenders = [
        str(path.relative_to(ROOT))
        for path in paths
        if _EM_DASH in path.read_text(encoding="utf-8")
    ]
    assert offenders == []


def test_citation_names_the_author_and_has_no_orcid():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "Parsa" in text
    assert "Riahi" in text
    assert "orcid" not in text.lower()
