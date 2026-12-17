"""Load a dependency that is allowed to be missing."""

from __future__ import annotations

import importlib
from typing import Any


def optional_module(name: str) -> Any:
    """Return an imported module, or ``None`` when it is not installed."""

    try:
        return importlib.import_module(name)
    except ImportError:
        return None
