"""обёртка упаковки из scripts"""
from __future__ import annotations

import runpy
from pathlib import Path


if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).parent / "scripts" / "pack_submission.py"), run_name="__main__")
