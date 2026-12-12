"""тесты метрики"""
from __future__ import annotations

import numpy as np
import pandas as pd

from avito_ranking.metric import group_sizes, ndcg10


def frame():
    return pd.DataFrame(
        {
            "search_id": ["a", "a", "a", "b", "b"],
            "item_id": ["i1", "i2", "i3", "j1", "j2"],
            "target": [1, 0, 3, 0, 0],
        }
    )


def test_group_sizes():
    assert group_sizes(np.array(["a", "a", "b"])).tolist() == [2, 1]


def test_perfect_order():
    meta = frame()
    score, n_pos = ndcg10(meta, meta["target"].to_numpy(dtype=float))
    assert score == 1.0
    assert n_pos == 1


def test_tie_break_by_item_id():
    meta = pd.DataFrame(
        {
            "search_id": ["s", "s"],
            "item_id": ["a", "b"],
            "target": [0, 1],
        }
    )
    assert ndcg10(meta, np.array([0.0, 0.0]))[0] < 1.0
    meta["target"] = [1, 0]
    assert ndcg10(meta, np.array([0.0, 0.0]))[0] == 1.0


def test_only_positive_searches_count():
    meta = frame()
    score, n_pos = ndcg10(meta, np.array([0.0, 0.0, 0.0, 0.0, 0.0]))
    assert n_pos == 1
    assert 0.0 <= score < 1.0
