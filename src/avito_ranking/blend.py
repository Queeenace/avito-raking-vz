"""бленд прогнозов"""
from __future__ import annotations

import pandas as pd

from .paths import resolve


def blend_files(inputs: list[str], weights: list[float], output: str, rank: bool = True) -> None:
    if len(weights) != len(inputs):
        raise ValueError("weights count must match inputs")

    def read(path: str) -> pd.DataFrame:
        path = str(resolve(path))
        if path.endswith(".pkl"):
            return pd.read_pickle(path)
        return pd.read_csv(path)

    base = read(inputs[0])[["search_id", "item_id"]].copy()
    for idx, (path, _) in enumerate(zip(inputs, weights)):
        frame = read(path)[["search_id", "item_id", "score"]].rename(columns={"score": f"score_{idx}"})
        base = base.merge(frame, on=["search_id", "item_id"], how="left", validate="one_to_one")
        if base[f"score_{idx}"].isna().any():
            raise ValueError(f"missing predictions for {path}")

    base["score"] = 0.0
    for idx, weight in enumerate(weights):
        if rank:
            values = base.groupby("search_id", sort=False)[f"score_{idx}"].rank(pct=True, method="average")
        else:
            values = base[f"score_{idx}"]
        base["score"] += weight * values

    out = resolve(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    base[["search_id", "item_id", "score"]].to_csv(out, index=False)
