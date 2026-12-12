"""xgboost"""
from __future__ import annotations

import xgboost as xgb


def make_params(cfg: dict) -> dict:
    params = dict(cfg.get("params", {}))
    params.setdefault("tree_method", "hist")
    params.setdefault("device", "cuda")
    params.setdefault("nthread", 6)
    params.setdefault("verbosity", 1)
    params["seed"] = cfg.get("seed", 42)
    return params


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
    metric=None,
    max_bin: int = 256,
):
    dtrain = xgb.QuantileDMatrix(X_tr, label=y_tr, group=groups_tr, max_bin=max_bin)
    if X_va is None:
        return xgb.train(params, dtrain, num_boost_round=rounds)
    dvalid = xgb.QuantileDMatrix(
        X_va, label=y_va, group=groups_va, max_bin=max_bin, ref=dtrain
    )
    kwargs = dict(
        num_boost_round=rounds,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=early_stopping,
        verbose_eval=50,
    )
    if metric is not None:
        kwargs["custom_metric"] = metric
    return xgb.train(params, dtrain, **kwargs)


def predict(model, X, iteration_range=None) -> np.ndarray:
    dtest = xgb.DMatrix(X, nthread=6)
    if iteration_range is None:
        return model.predict(dtest)
    return model.predict(dtest, iteration_range=iteration_range)
