"""прогноз сохранённой моделью"""
from __future__ import annotations

from .config import load_config
from .features import load_features
from .paths import resolve


def score(model_type: str, config_path: str, model_path: str, output: str) -> None:
    import lightgbm as lgb
    import xgboost as xgb

    cfg = load_config(config_path)
    X, names, meta = load_features(cfg["features"])
    is_test = meta["is_test"].to_numpy().astype(bool)
    X_te, meta_te = X[is_test], meta[is_test]
    del X

    model_path = str(resolve(model_path))
    if model_type == "lgbm":
        model = lgb.Booster(model_file=model_path)
        preds = model.predict(X_te, num_threads=cfg.get("num_threads", 6))
    else:
        model = xgb.Booster()
        model.load_model(model_path)
        preds = model.predict(xgb.DMatrix(X_te, nthread=6))

    out = meta_te[["search_id", "item_id"]].copy()
    out["score"] = preds
    target = resolve(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False)
