"""метрики и подготовка валидации"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TARGET


def group_sizes(ids: np.ndarray) -> np.ndarray:
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int32)
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    return np.diff(np.concatenate(([0], change, [len(ids)]))).astype(np.int32)


def ndcg10(meta: pd.DataFrame, scores: np.ndarray) -> tuple[float, int]:
    """точный ndcg10 по правилам соревнования"""
    frame = meta[["search_id", "item_id", TARGET]].copy()
    frame["score"] = np.asarray(scores, dtype=np.float64)
    frame = frame.sort_values(
        ["search_id", "score", "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    frame["pos"] = frame.groupby("search_id", sort=False).cumcount() + 1
    frame["gain"] = frame[TARGET].to_numpy(dtype=np.float64) / np.log2(frame["pos"].to_numpy() + 1)
    dcg = frame.loc[frame["pos"] <= 10].groupby("search_id", sort=False)["gain"].sum()

    ideal = meta[["search_id", "item_id", TARGET]].copy()
    ideal = ideal.sort_values(
        ["search_id", TARGET, "item_id"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    ideal["pos"] = ideal.groupby("search_id", sort=False).cumcount() + 1
    ideal["gain"] = ideal[TARGET].to_numpy(dtype=np.float64) / np.log2(ideal["pos"].to_numpy() + 1)
    idcg = ideal.loc[ideal["pos"] <= 10].groupby("search_id", sort=False)["gain"].sum()

    has_action = meta.groupby("search_id", sort=False)[TARGET].max() > 0
    per_search = dcg.reindex(idcg.index).fillna(0.0) / idcg.replace(0.0, np.nan)
    per_search = per_search[has_action.reindex(per_search.index).fillna(False)]
    return float(per_search.mean()), int(has_action.sum())


def prepare_validation(meta: pd.DataFrame):
    """группы позиции и идеальный dcg для ndcg"""
    search = meta["search_id"].to_numpy()
    g, _ = pd.factorize(search, sort=False)
    g = g.astype(np.int32)
    if np.any(np.diff(g) < 0):
        raise ValueError("validation groups are not contiguous")
    sizes = np.bincount(g, minlength=g.max() + 1)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    item = meta["item_id"].to_numpy()
    order = np.lexsort((item, g))
    lex_rank = np.empty(len(meta), dtype=np.int32)
    lex_rank[order] = np.arange(len(meta), dtype=np.int32) - np.repeat(starts, sizes)
    y = meta[TARGET].to_numpy(dtype=np.float64)

    ordered = np.lexsort((lex_rank, -y, g))
    y_sorted = y[ordered]
    g_sorted = g[ordered]
    pos = np.arange(len(meta)) - np.repeat(starts, sizes)
    contrib = np.where(pos < 10, y_sorted / np.log2(pos + 2.0), 0.0)
    ideal = np.bincount(g_sorted, weights=contrib, minlength=len(sizes))
    has_action = np.bincount(g, weights=y, minlength=len(sizes)) > 0
    return g, sizes, starts, lex_rank, ideal, has_action


class NdcgFeval:
    """точный ndcg10 для lightgbm"""

    def __init__(self, g, sizes, starts, lex_rank, ideal, has_action):
        self.g = g
        self.sizes = sizes
        self.starts = starts
        self.lex_rank = lex_rank
        self.ideal = ideal
        self.has_action = has_action
        self.n_groups = len(sizes)

    def __call__(self, preds: np.ndarray, dataset):
        y = dataset.get_label()
        order = np.lexsort((self.lex_rank, -preds, self.g))
        y_sorted = y[order]
        g_sorted = self.g[order]
        pos = np.arange(len(preds)) - np.repeat(self.starts, self.sizes)
        contrib = np.where(pos < 10, y_sorted / np.log2(pos + 2.0), 0.0)
        dcg = np.bincount(g_sorted, weights=contrib, minlength=self.n_groups)
        per = dcg[self.has_action] / self.ideal[self.has_action]
        return "ndcg10", float(per.mean()), True


class XgbNdcgMetric:
    """точный ndcg10 для xgboost"""

    def __init__(self, g, sizes, starts, lex_rank, ideal, has_action):
        self.g = g
        self.sizes = sizes
        self.starts = starts
        self.lex_rank = lex_rank
        self.ideal = ideal
        self.has_action = has_action
        self.n_groups = len(sizes)

    def __call__(self, preds: np.ndarray, dataset):
        y = dataset.get_label()
        order = np.lexsort((self.lex_rank, -preds, self.g))
        y_sorted = y[order]
        g_sorted = self.g[order]
        pos = np.arange(len(preds)) - np.repeat(self.starts, self.sizes)
        contrib = np.where(pos < 10, y_sorted / np.log2(pos + 2.0), 0.0)
        dcg = np.bincount(g_sorted, weights=contrib, minlength=self.n_groups)
        per = dcg[self.has_action] / self.ideal[self.has_action]
        return "neg_ndcg", float(-per.mean())
