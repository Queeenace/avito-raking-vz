"""обучение и валидация"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from .config import load_config
from .data import TARGET
from .features import load_features
from .metric import NdcgFeval, XgbNdcgMetric, ndcg10, prepare_validation
from .models import lgbm, xgb
from .paths import resolve

logger = logging.getLogger(__name__)


def _load(cfg: dict):
    X, names, meta = load_features(cfg["features"])
    drop = cfg.get("drop_features") or []
    if drop:
        use = np.array([not n.startswith(tuple(drop)) for n in names])
        X = X[:, use]
        names = [n for n, keep in zip(names, use) if keep]
    return X, names, meta


def _groups(meta: pd.DataFrame):
    g, _ = pd.factorize(meta["search_id"], sort=False)
    g = g.astype(np.int32)
    return g, np.bincount(g, minlength=g.max() + 1)


def _cat_idx(names: list[str], cfg: dict) -> list[int]:
    cats = set(cfg.get("categorical") or [])
    return [i for i, name in enumerate(names) if name in cats]


def _masks(meta: pd.DataFrame, valid_day: int):
    days = meta["day"].to_numpy()
    is_test = meta["is_test"].to_numpy()
    return (is_test == 0) & (days < valid_day), (is_test == 0) & (days == valid_day)


def _save_oof(path: str | None, meta: pd.DataFrame, preds: np.ndarray) -> None:
    if not path:
        return
    out = meta[["search_id", "item_id"]].copy()
    out["score"] = preds
    target = resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_pickle(target)


def _save_model(model, path: str | None) -> None:
    if not path:
        return
    target = resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(target)


def _write_submission(meta: pd.DataFrame, preds: np.ndarray, path: str | None) -> None:
    if not path:
        return
    out = meta[["search_id", "item_id"]].copy()
    out["score"] = preds
    target = resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False)


def validate(model_type: str, config_path: str) -> float:
    cfg = load_config(config_path)
    X, names, meta = _load(cfg)
    valid_day = int(cfg.get("valid_day", 4))
    tr_mask, va_mask = _masks(meta, valid_day)
    X_tr, X_va = X[tr_mask], X[va_mask]
    del X
    meta_tr, meta_va = meta[tr_mask], meta[va_mask]
    y_tr = meta_tr[TARGET].to_numpy(dtype=np.float32)
    y_va = meta_va[TARGET].to_numpy(dtype=np.float32)
    g_tr, tr_sizes = _groups(meta_tr)
    g_va, va_sizes, va_starts, lex_rank, ideal, has_action = prepare_validation(meta_va)
    cat_idx = _cat_idx(names, cfg)
    rounds = int(cfg["rounds"]["validate"])
    early = cfg.get("early_stopping")

    t0 = time.time()
    if model_type == "lgbm":
        params = lgbm.make_params(cfg)
        label, weight = lgbm.make_labels(y_tr, params.get("objective", "binary"), cfg.get("weight_contact", 1.0))
        feval = NdcgFeval(g_va, va_sizes, va_starts, lex_rank, ideal, has_action)
        model = lgbm.fit(
            X_tr, label, tr_sizes, params, rounds,
            X_va=X_va, y_va=y_va, groups_va=va_sizes,
            early_stopping=early, feval=feval, cat_idx=cat_idx, weight=weight,
        )
        preds = lgbm.predict(model, X_va, cfg.get("num_threads", 6))
    else:
        params = xgb.make_params(cfg)
        params["disable_default_eval_metric"] = 1
        metric = XgbNdcgMetric(g_va, va_sizes, va_starts, lex_rank, ideal, has_action)
        model = xgb.fit(
            X_tr, y_tr, tr_sizes, params, rounds,
            X_va=X_va, y_va=y_va, groups_va=va_sizes,
            early_stopping=early, metric=metric, max_bin=cfg.get("max_bin", 256),
        )
        preds = xgb.predict(model, X_va, iteration_range=(0, model.best_iteration + 1))

    score, n_pos = ndcg10(meta_va, preds)
    logger.info("model %s exact ndcg10 %.6f positive searches %s time %.1fs", model_type, score, n_pos, time.time() - t0)
    _save_oof(cfg.get("outputs", {}).get("oof"), meta_va, preds)
    _save_model(model, cfg.get("outputs", {}).get("model"))
    return score


def train(model_type: str, config_path: str, output: str | None = None) -> None:
    cfg = load_config(config_path)
    X, names, meta = _load(cfg)
    is_test = meta["is_test"].to_numpy().astype(bool)
    X_tr, X_te = X[~is_test], X[is_test]
    del X
    meta_tr, meta_te = meta[~is_test], meta[is_test]
    y_tr = meta_tr[TARGET].to_numpy(dtype=np.float32)
    g_tr, tr_sizes = _groups(meta_tr)
    cat_idx = _cat_idx(names, cfg)
    rounds = int(cfg["rounds"]["full"])

    t0 = time.time()
    if model_type == "lgbm":
        params = lgbm.make_params(cfg)
        label, weight = lgbm.make_labels(y_tr, params.get("objective", "binary"), cfg.get("weight_contact", 1.0))
        model = lgbm.fit(X_tr, label, tr_sizes, params, rounds, cat_idx=cat_idx, weight=weight)
        preds = lgbm.predict(model, X_te, cfg.get("num_threads", 6))
    else:
        params = xgb.make_params(cfg)
        params["disable_default_eval_metric"] = 1
        model = xgb.fit(X_tr, y_tr, tr_sizes, params, rounds, max_bin=cfg.get("max_bin", 256))
        preds = xgb.predict(model, X_te)

    outputs = cfg.get("outputs", {})
    _write_submission(meta_te, preds, output or outputs.get("submission"))
    _save_model(model, outputs.get("model"))
    if outputs.get("predictions"):
        target = resolve(outputs["predictions"])
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, preds)
    logger.info("model %s trained %.1fs rows %s", model_type, time.time() - t0, len(preds))
