"""lightgbm"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np


def make_params(cfg: dict) -> dict:
    params = dict(cfg.get("params", {}))
    params.setdefault("metric", "None")
    params.setdefault("verbosity", -1)
    params.setdefault("force_col_wise", True)
    params.setdefault("num_threads", 6)
    params["seed"] = cfg.get("seed", 42)
    return params


def make_labels(y: np.ndarray, objective: str, weight_contact: float = 1.0):
    if objective == "binary":
        label = (y > 0).astype(np.float32)
        weight = None
        if weight_contact != 1.0:
            weight = np.where(y == 3, weight_contact, 1.0).astype(np.float32)
        return label, weight
    return y.astype(np.float32), None


def fit(
    X_tr,
    y_tr,
    groups_tr,
    params: dict,
    rounds: int,
    X_va=None,
    y_va=None,
    groups_va=None,
    early_stopping: int | None = None,
    feval=None,
    cat_idx: list[int] | None = None,
    weight=None,
):
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=weight,
        group=groups_tr,
        categorical_feature=cat_idx or [],
        free_raw_data=False,
    )
    valid_sets = []
    callbacks = [lgb.log_evaluation(50)]
    if X_va is not None:
        dvalid = lgb.Dataset(
            X_va,
            label=y_va,
            group=groups_va,
            categorical_feature=cat_idx or [],
            reference=dtrain,
            free_raw_data=False,
        )
        valid_sets = [dvalid]
        if early_stopping:
            callbacks.append(lgb.early_stopping(early_stopping, first_metric_only=True))
    return lgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=valid_sets,
        feval=feval,
        callbacks=callbacks,
    )


def predict(model, X, num_threads: int = 6) -> np.ndarray:
    return model.predict(X, num_threads=num_threads)
