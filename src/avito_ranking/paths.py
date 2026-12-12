"""пути проекта"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"
FEATURES_DIR = ARTIFACTS_DIR / "features"
MODELS_DIR = ARTIFACTS_DIR / "models"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
SUBMISSIONS_DIR = ARTIFACTS_DIR / "submissions"
TRAIN_PATH = RAW_DIR / "train.csv.gz"
TEST_PATH = RAW_DIR / "test.csv.gz"
SAMPLE_SUBMISSION_PATH = RAW_DIR / "sample_submission.csv"


def ensure_artifact_dirs() -> None:
    for path in (FEATURES_DIR, MODELS_DIR, PREDICTIONS_DIR, SUBMISSIONS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
