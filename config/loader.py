"""Tiny YAML config loader used by jobs and training scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from config.settings import REPO_ROOT


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file. Relative paths resolve against the repo root."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}
