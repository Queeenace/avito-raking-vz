"""конфиги"""
from __future__ import annotations

from pathlib import Path

import yaml

from .paths import resolve


def load_config(path: str | Path) -> dict:
    with resolve(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)
