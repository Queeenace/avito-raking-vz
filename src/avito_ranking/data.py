"""загрузка train и test"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import TEST_PATH, TRAIN_PATH

TARGET = "target"
CAT_FEATURES = ["category", "location_id"]

READ_DTYPES = {
    "day": "int16",
    "pctr": "float32",
    "price": "int64",
    "item_age_days": "float32",
    "category": "int32",
    "location_id": "int32",
    "user_known": "float32",
    "user_history_present": "float32",
    "user_views_7d": "float32",
    "user_item_views_7d": "float32",
    "user_logcat_views_7d": "float32",
    "user_item_hours_since_view": "float32",
    "user_logcat_view_share_7d": "float32",
    "user_logcat_hours_since_view": "float32",
    "user_logcat_median_view_price_7d": "float32",
    "price_vs_user_logcat_median_7d": "float32",
    TARGET: "int8",
}


def load_raw(train_path=TRAIN_PATH, test_path=TEST_PATH) -> pd.DataFrame:
    train = pd.read_csv(train_path, dtype=READ_DTYPES)
    test = pd.read_csv(test_path, dtype={k: v for k, v in READ_DTYPES.items() if k != TARGET})
    train["is_test"] = np.int8(0)
    test["is_test"] = np.int8(1)
    test[TARGET] = np.nan
    return pd.concat([train, test], ignore_index=True)
