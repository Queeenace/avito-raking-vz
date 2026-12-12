"""анализ oof прогнозов"""
from __future__ import annotations

import argparse

import pandas as pd

from avito_ranking.data import TARGET
from avito_ranking.features import load_features
from avito_ranking.metric import ndcg10
from avito_ranking.paths import TRAIN_PATH


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="v3")
    parser.add_argument("--oof", required=True)
    parser.add_argument("--day", type=int, default=4)
    args = parser.parse_args()

    _, _, meta = load_features(args.features)
    mask = (meta["is_test"] == 0) & (meta["day"] == args.day)
    meta = meta[mask].reset_index(drop=True)
    oof = pd.read_pickle(args.oof)
    meta = meta.merge(oof, on=["search_id", "item_id"], how="left", validate="one_to_one")
    if meta["score"].isna().any():
        raise ValueError("missing oof predictions")

    score, n_pos = ndcg10(meta, meta["score"].to_numpy())
    print(f"ndcg10 {score:.6f} positive searches {n_pos}")

    frame = meta[["search_id", "item_id", TARGET, "score"]].copy()
    frame["rank"] = frame.groupby("search_id", sort=False)["score"].rank(ascending=False, method="first")
    pos = frame[frame[TARGET] > 0]
    for k in (1, 3, 5, 10):
        hit = pos[pos["rank"] <= k].groupby("search_id").size()
        frac = hit.reindex(pos["search_id"].unique()).fillna(0).gt(0).mean()
        print(f"top{k} {frac:.4f}")

    pctr = pd.read_csv(TRAIN_PATH, usecols=["search_id", "item_id", "pctr", "day"])
    pctr = pctr[pctr["day"] == args.day][["search_id", "item_id", "pctr"]]
    meta = meta.merge(pctr, on=["search_id", "item_id"], how="left", validate="one_to_one")
    print(f"pctr ndcg10 {ndcg10(meta, meta['pctr'].to_numpy())[0]:.6f}")


if __name__ == "__main__":
    main()
