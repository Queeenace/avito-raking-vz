"""сборка признаков"""
from __future__ import annotations

import logging
import time

import numpy as np

from .config import load_config
from .data import load_raw
from .features import build_features, save_features
from .paths import ensure_artifact_dirs

logger = logging.getLogger(__name__)


def run(config_path: str, sample: int = 0, use_text: bool | None = None) -> None:
    cfg = load_config(config_path)
    name = cfg.get("name", "v3")
    use_text = cfg.get("use_text", True) if use_text is None else use_text

    t0 = time.time()
    if sample:
        from .data import READ_DTYPES, TRAIN_PATH
        import pandas as pd

        train = pd.read_csv(TRAIN_PATH, nrows=sample, dtype=READ_DTYPES)
        train["is_test"] = 0
        df = train
    else:
        df = load_raw()
    logger.info("rows %s load %.1fs", f"{len(df):,}", time.time() - t0)

    X, names, meta = build_features(df, use_text=use_text)
    logger.info("features %s build %.1fs", X.shape, time.time() - t0)
    logger.info("nan share %.4f", np.isnan(X).mean())

    if sample:
        return
    ensure_artifact_dirs()
    save_features(name, X, names, meta)
    logger.info("saved %s total %.1fs", name, time.time() - t0)
