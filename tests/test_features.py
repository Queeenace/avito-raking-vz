"""тесты признаков"""
from __future__ import annotations

import numpy as np
import pandas as pd

from avito_ranking import features
from avito_ranking.features import build_features, load_features, save_features


def small_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "search_id": ["s1", "s1", "s1", "s2", "s2", "s2"],
            "item_id": ["a", "b", "c", "d", "e", "f"],
            "day": [0, 0, 0, 1, 1, 1],
            "pctr": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "price": [100, 200, 300, 400, 500, 600],
            "item_age_days": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "category": [1, 1, 1, 2, 2, 2],
            "location_id": [10, 10, 10, 20, 20, 20],
            "query": ["query one"] * 3 + ["query two"] * 3,
            "title": ["title a", "title b", "title c", "title d", "title e", "title f"],
            "user_known": [1, 1, 1, 0, 0, 0],
            "user_history_present": [1, 1, 1, 0, 0, 0],
            "user_views_7d": [10, 10, 10, np.nan, np.nan, np.nan],
            "user_item_views_7d": [0, 0, 0, 0, 0, 0],
            "user_logcat_views_7d": [5, 5, 5, 0, 0, 0],
            "user_item_hours_since_view": [np.nan] * 6,
            "user_logcat_view_share_7d": [0.5, 0.5, 0.5, np.nan, np.nan, np.nan],
            "user_logcat_hours_since_view": [10, 10, 10, np.nan, np.nan, np.nan],
            "user_logcat_median_view_price_7d": [1000, 1000, 1000, np.nan, np.nan, np.nan],
            "price_vs_user_logcat_median_7d": [-2, -1, 0, np.nan, np.nan, np.nan],
            "target": [0, 1, 0, 0, 3, 0],
            "is_test": [0, 0, 0, 0, 0, 0],
        }
    )


def test_build_features_shape():
    X, names, meta = build_features(small_frame(), use_text=False)
    assert X.shape == (6, len(names))
    assert X.dtype == np.float32
    assert np.isfinite(X[~np.isnan(X)]).all()
    assert len(meta) == 6
    assert "pctr_rank" in names


def test_target_encoding_no_same_day_leak():
    X, names, meta = build_features(small_frame(), use_text=False)
    day0 = meta["day"].to_numpy() == 0
    te = X[:, names.index("query_te")]
    assert np.isnan(te[day0]).all()


def test_save_load_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "FEATURES_DIR", tmp_path)
    X, names, meta = build_features(small_frame(), use_text=False)
    save_features("tiny", X, names, meta)
    X2, names2, meta2 = load_features("tiny")
    assert names2 == names
    assert np.allclose(X2, X, equal_nan=True)
    assert len(meta2) == len(meta)
