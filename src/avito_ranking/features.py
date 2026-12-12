"""признаки для ранжирования"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import TARGET
from .paths import FEATURES_DIR


def _contiguous_group_codes(search_ids: pd.Series) -> tuple[np.ndarray, int]:
    """коды search_id с проверкой соседних строк"""
    codes, _ = pd.factorize(search_ids, sort=False)
    if len(codes) and np.any(np.diff(codes) < 0):
        # строки одной выдачи идут подряд
        raise ValueError("search_id groups are not contiguous")
    return codes.astype(np.int32), int(codes.max()) + 1


def _group_array_stat(values: np.ndarray, groups: np.ndarray, n_groups: int, how: str) -> np.ndarray:
    """groupby через bincount"""
    if how == "sum":
        out = np.bincount(groups, weights=values, minlength=n_groups)
    elif how == "mean":
        out = np.bincount(groups, weights=values, minlength=n_groups)
        out = out / np.maximum(np.bincount(groups, minlength=n_groups), 1)
    elif how == "max":
        out = np.full(n_groups, -np.inf, dtype=np.float64)
        np.maximum.at(out, groups, values)
    elif how == "min":
        out = np.full(n_groups, np.inf, dtype=np.float64)
        np.minimum.at(out, groups, values)
    else:
        raise ValueError(how)
    return out[groups]


def _map_codes(series: pd.Series) -> tuple[np.ndarray, int]:
    """id в целочисленный код"""
    codes, _ = pd.factorize(series, sort=False)
    return codes.astype(np.int32), int(codes.max()) + 1


def _pair_similarity_features(
    q_codes: np.ndarray,
    t_codes: np.ndarray,
    q_mat,
    t_mat,
    prefix: str,
    chunk_size: int = 200_000,
) -> dict[str, np.ndarray]:
    """косинус покрытие и jaccard для пар строк"""
    n = len(q_codes)
    q_nnz_all = np.diff(q_mat.indptr).astype(np.float32)
    t_nnz_all = np.diff(t_mat.indptr).astype(np.float32)
    cosine = np.zeros(n, dtype=np.float32)
    q_cov = np.zeros(n, dtype=np.float32)
    t_cov = np.zeros(n, dtype=np.float32)
    jaccard = np.zeros(n, dtype=np.float32)

    # чанки для экономии памяти
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        a = q_mat[q_codes[start:end]]
        b = t_mat[t_codes[start:end]]
        cosine[start:end] = np.asarray(a.multiply(b).sum(axis=1)).ravel()

        # бинаризация и общие токены
        a.data[:] = 1.0
        b.data[:] = 1.0
        common = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        qn = q_nnz_all[q_codes[start:end]]
        tn = t_nnz_all[t_codes[start:end]]
        q_cov[start:end] = common / np.maximum(qn, 1.0) * (qn > 0)
        t_cov[start:end] = common / np.maximum(tn, 1.0) * (tn > 0)
        union = qn + tn - common
        jaccard[start:end] = common / np.maximum(union, 1.0) * (union > 0)
        if (start // chunk_size) % 5 == 0:
            print(f"  {prefix} similarity: {end:,}/{n:,}", flush=True)

    return {
        f"{prefix}_cos": cosine,
        f"{prefix}_q_cov": q_cov,
        f"{prefix}_t_cov": t_cov,
        f"{prefix}_jaccard": jaccard,
    }


def _text_similarity_features(
    query: pd.Series,
    title: pd.Series,
) -> dict[str, np.ndarray]:
    """word и char tf-idf сходство запроса и заголовка"""
    q_text = query.fillna("").astype(str).str.lower().str.strip()
    t_text = title.fillna("").astype(str).str.lower().str.strip()

    # уникальные строки и коды
    q_codes, q_uniq = pd.factorize(q_text, sort=False)
    t_codes, t_uniq = pd.factorize(t_text, sort=False)
    q_uniq = np.asarray(q_uniq, dtype=object)
    t_uniq = np.asarray(t_uniq, dtype=object)

    out: dict[str, np.ndarray] = {}

    # слова точные совпадения
    print(f"  word tfidf: fitting on {len(t_uniq):,} unique titles", flush=True)
    word_vec = TfidfVectorizer(
        lowercase=False,
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 1),
        min_df=5,
        max_features=200_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    word_vec.fit(t_uniq)
    print(f"  word vocabulary {len(word_vec.vocabulary_):,}", flush=True)
    out.update(
        _pair_similarity_features(
            q_codes,
            t_codes,
            word_vec.transform(q_uniq),
            word_vec.transform(t_uniq),
            "word",
        )
    )
    del word_vec

    # char 4-граммы для словоформ и опечаток
    print(f"  char tfidf: fitting on {len(t_uniq):,} unique titles", flush=True)
    char_vec = TfidfVectorizer(
        lowercase=False,
        analyzer="char_wb",
        ngram_range=(4, 4),
        min_df=10,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    char_vec.fit(t_uniq)
    print(f"  char vocabulary {len(char_vec.vocabulary_):,}", flush=True)
    out.update(
        _pair_similarity_features(
            q_codes,
            t_codes,
            char_vec.transform(q_uniq),
            char_vec.transform(t_uniq),
            "char",
        )
    )
    del char_vec

    # длины и вхождение запроса в заголовок
    q_in_t = np.fromiter(
        ((len(qq) > 0) and (qq in tt) for qq, tt in zip(q_text, t_text)),
        dtype=bool,
        count=len(q_text),
    )
    out["query_in_title"] = q_in_t.astype(np.float32)
    out["q_len_chars"] = q_text.str.len().to_numpy(dtype=np.float32)
    out["t_len_chars"] = t_text.str.len().to_numpy(dtype=np.float32)
    out["q_len_words"] = q_text.str.count(r"\w+").to_numpy(dtype=np.float32)
    out["t_len_words"] = t_text.str.count(r"\w+").to_numpy(dtype=np.float32)
    return out


def _add_target_encodings(
    df: pd.DataFrame,
    feats: dict[str, np.ndarray],
    add,
    key_specs: list[tuple[str, np.ndarray, int, float]],
) -> None:
    """target encoding по прошлым дням без утечки"""
    is_test = df["is_test"].to_numpy().astype(bool)
    train_mask = ~is_test
    day = df["day"].to_numpy().astype(np.int64)
    y = df[TARGET].to_numpy(dtype=np.float32)
    action = (y > 0).astype(np.float32)

    # prior по прошлым дням
    sum_by_day = np.bincount(day[train_mask], weights=y[train_mask], minlength=5)
    act_by_day = np.bincount(day[train_mask], weights=action[train_mask], minlength=5)
    cnt_by_day = np.bincount(day[train_mask], minlength=5).astype(np.float64)
    cum_sum = np.cumsum(sum_by_day)
    cum_act = np.cumsum(act_by_day)
    cum_cnt = np.cumsum(cnt_by_day)
    prior_target = np.zeros(5, dtype=np.float64)
    prior_action = np.zeros(5, dtype=np.float64)
    prior_target[1:] = cum_sum[:-1] / np.maximum(cum_cnt[:-1], 1.0)
    prior_action[1:] = cum_act[:-1] / np.maximum(cum_cnt[:-1], 1.0)
    prior_target[0] = np.nan  # для дня 0 истории нет
    prior_action[0] = np.nan
    test_prior_target = cum_sum[-1] / max(cum_cnt[-1], 1.0)
    test_prior_action = cum_act[-1] / max(cum_cnt[-1], 1.0)

    # для train прошлый день для test весь train
    row_idx = np.clip(day - 1, 0, 4)
    row_idx[is_test] = 4

    for name, codes, n_codes, alpha in key_specs:
        # суммы target действий и количества по дням
        s_t = np.zeros((n_codes, 5), dtype=np.float32)
        s_a = np.zeros((n_codes, 5), dtype=np.float32)
        s_c = np.zeros((n_codes, 5), dtype=np.float32)
        np.add.at(s_t, (codes[train_mask], day[train_mask]), y[train_mask])
        np.add.at(s_a, (codes[train_mask], day[train_mask]), action[train_mask])
        np.add.at(s_c, (codes[train_mask], day[train_mask]), 1.0)
        np.cumsum(s_t, axis=1, out=s_t)
        np.cumsum(s_a, axis=1, out=s_a)
        np.cumsum(s_c, axis=1, out=s_c)

        # значения только до текущего дня
        num_t = s_t[codes, row_idx].astype(np.float64)
        num_a = s_a[codes, row_idx].astype(np.float64)
        cnt = s_c[codes, row_idx].astype(np.float64)

        # сглаживание к prior
        p_t = np.where(is_test, test_prior_target, prior_target[np.clip(day, 0, 4)])
        p_a = np.where(is_test, test_prior_action, prior_action[np.clip(day, 0, 4)])
        enc_t = (num_t + alpha * p_t) / (cnt + alpha)
        enc_a = (num_a + alpha * p_a) / (cnt + alpha)
        no_history = train_mask & (day == 0)
        enc_t[no_history] = np.nan
        enc_a[no_history] = np.nan

        add(f"{name}_te", enc_t)
        add(f"{name}_action_te", enc_a)
        add(f"{name}_hist_n", np.log1p(cnt))
        add(f"{name}_has_hist", (cnt > 0).astype(np.float32))
        del s_t, s_a, s_c, num_t, num_a, cnt


def build_features(df: pd.DataFrame, use_text: bool = True) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """собирает матрицу признаков и метаданные"""
    n_rows = len(df)
    g, n_groups = _contiguous_group_codes(df["search_id"])
    gsizes = np.bincount(g, minlength=n_groups).astype(np.float32)
    feats: dict[str, np.ndarray] = {}

    def add(name: str, values) -> None:
        # все признаки во float32
        arr = np.asarray(values)
        if arr.dtype != np.float32:
            arr = arr.astype(np.float32)
        feats[name] = arr

    # базовые и пользовательские признаки
    print("  basic features", flush=True)
    pctr = df["pctr"].to_numpy(dtype=np.float32)
    price = df["price"].to_numpy(dtype=np.float64)
    age = df["item_age_days"].to_numpy(dtype=np.float32)
    log_price = np.log1p(np.clip(price, 0, None)).astype(np.float32)
    log_age = np.log1p(np.clip(age, 0, None)).astype(np.float32)

    add("pctr", pctr)
    p = np.clip(pctr.astype(np.float64), 1e-6, 1 - 1e-6)
    add("pctr_logit", np.log(p / (1 - p)))
    add("price", price)
    add("log_price", log_price)
    add("price_zero", (price <= 0).astype(np.float32))
    add("item_age_days", age)
    add("log_item_age", log_age)
    add("category", df["category"].to_numpy())
    add("location_id", df["location_id"].to_numpy())

    add("user_known", df["user_known"].to_numpy())
    add("user_history_present", df["user_history_present"].to_numpy())
    uviews = df["user_views_7d"].to_numpy(dtype=np.float32)
    add("log_user_views", np.log1p(np.clip(uviews, 0, None)))
    item_views = df["user_item_views_7d"].to_numpy(dtype=np.float32)
    add("log_user_item_views", np.log1p(np.clip(item_views, 0, None)))
    add("user_item_viewed", (item_views > 0).astype(np.float32))
    lviews = df["user_logcat_views_7d"].to_numpy(dtype=np.float32)
    add("log_user_logcat_views", np.log1p(np.clip(lviews, 0, None)))
    add("user_logcat_view_share_7d", df["user_logcat_view_share_7d"].to_numpy())
    item_hours = df["user_item_hours_since_view"].to_numpy(dtype=np.float32)
    add("log_user_item_hours", np.log1p(np.clip(item_hours, 0, None)))
    add("has_item_view_recency", (~np.isnan(item_hours)).astype(np.float32))
    logcat_hours = df["user_logcat_hours_since_view"].to_numpy(dtype=np.float32)
    add("log_user_logcat_hours", np.log1p(np.clip(logcat_hours, 0, None)))
    add("has_logcat_view_recency", (~np.isnan(logcat_hours)).astype(np.float32))
    cat_median = df["user_logcat_median_view_price_7d"].to_numpy(dtype=np.float32)
    add("log_user_logcat_median_price", np.log1p(np.clip(cat_median, 0, None)))
    add("has_user_logcat_median_price", (~np.isnan(cat_median)).astype(np.float32))
    add("price_vs_user_logcat_median_7d", df["price_vs_user_logcat_median_7d"].to_numpy())
    add("query_missing", df["query"].isna().to_numpy(dtype=np.float32))
    add("title_missing", df["title"].isna().to_numpy(dtype=np.float32))

    # ранги и отклонения внутри выдачи
    print("  group features", flush=True)
    add("search_size", gsizes[g])
    pctr_mean = _group_array_stat(pctr.astype(np.float64), g, n_groups, "mean").astype(np.float32)
    pctr_max = _group_array_stat(pctr.astype(np.float64), g, n_groups, "max").astype(np.float32)
    add("pctr_group_mean", pctr_mean)
    add("pctr_minus_mean", pctr - pctr_mean)
    add("pctr_minus_max", pctr - pctr_max)
    add("pctr_rel_max", pctr / np.maximum(pctr_max, 1e-6))

    s = pd.Series(pctr)
    add("pctr_rank", s.groupby(g).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    s = pd.Series(log_price)
    add("log_price_rank", s.groupby(g).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    price_median = s.groupby(g).transform("median").to_numpy(dtype=np.float32)
    add("log_price_group_median", price_median)
    add("log_price_minus_median", log_price - price_median)
    s = pd.Series(log_age)
    add("log_age_rank", s.groupby(g).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    age_median = s.groupby(g).transform("median").to_numpy(dtype=np.float32)
    add("log_age_group_median", age_median)
    add("log_age_minus_median", log_age - age_median)

    # частоты товаров запросов и заголовков
    print("  item/query frequency features", flush=True)
    i_codes, i_uniq_n = _map_codes(df["item_id"])
    i_count = np.bincount(i_codes, minlength=i_uniq_n).astype(np.float32)
    add("item_count", i_count[i_codes])
    add("log_item_count", np.log1p(i_count[i_codes]))
    item_pctr_mean = pd.Series(pctr).groupby(i_codes).transform("mean").to_numpy(dtype=np.float32)
    add("pctr_item_mean", item_pctr_mean)
    add("pctr_vs_item_mean", pctr - item_pctr_mean)

    pairs = pd.DataFrame({"i": i_codes, "g": g})
    pair_counts = pairs.drop_duplicates().groupby("i", sort=False).size()
    item_search_n = np.zeros(i_uniq_n, dtype=np.float32)
    item_search_n[pair_counts.index.to_numpy()] = pair_counts.to_numpy(dtype=np.float32)
    add("item_n_searches", item_search_n[i_codes])

    iday = pd.DataFrame({"i": i_codes, "d": df["day"].to_numpy()} if "day" in df else {"i": i_codes, "d": np.zeros(n_rows)})
    iday = iday.drop_duplicates()
    st = iday.groupby("i", sort=False)["d"].agg(["min", "max", "nunique"])
    for col, name in [("min", "item_first_day"), ("max", "item_last_day"), ("nunique", "item_n_days")]:
        arr = np.zeros(i_uniq_n, dtype=np.float32)
        arr[st.index.to_numpy()] = st[col].to_numpy(dtype=np.float32)
        add(name, arr[i_codes])
    add("item_day_span", feats["item_last_day"] - feats["item_first_day"])

    q_codes, q_uniq_n = _map_codes(df["query"].fillna(""))
    q_count = np.bincount(q_codes, minlength=q_uniq_n).astype(np.float32)
    add("query_count", q_count[q_codes])
    add("log_query_count", np.log1p(q_count[q_codes]))
    for stat, name in [("mean", "pctr_vs_query_mean")]:
        qmean = _group_array_stat(pctr.astype(np.float64), q_codes, q_uniq_n, stat).astype(np.float32)
        add(name, pctr - qmean)
    add("pctr_pct_in_query", pd.Series(pctr).groupby(q_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    add("price_pct_in_query", pd.Series(log_price).groupby(q_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    add("age_pct_in_query", pd.Series(log_age).groupby(q_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    qpairs = pd.DataFrame({"q": q_codes, "g": g}).drop_duplicates().groupby("q", sort=False).size()
    query_search_n = np.zeros(q_uniq_n, dtype=np.float32)
    query_search_n[qpairs.index.to_numpy()] = qpairs.to_numpy(dtype=np.float32)
    add("query_n_searches", query_search_n[q_codes])

    t_codes, t_uniq_n = _map_codes(df["title"].fillna(""))
    t_count = np.bincount(t_codes, minlength=t_uniq_n).astype(np.float32)
    add("title_count", t_count[t_codes])
    add("log_title_count", np.log1p(t_count[t_codes]))
    qt_codes, qt_uniq_n = _map_codes(q_codes.astype(np.int64) * t_uniq_n + t_codes)
    qt_count = np.bincount(qt_codes, minlength=qt_uniq_n).astype(np.float32)
    add("query_title_count", qt_count[qt_codes])
    qi_codes, qi_uniq_n = _map_codes(q_codes.astype(np.int64) * i_uniq_n + i_codes)
    qi_count = np.bincount(qi_codes, minlength=qi_uniq_n).astype(np.float32)
    add("query_item_count", qi_count[qi_codes])

    qday = pd.DataFrame({"q": q_codes, "d": df["day"].to_numpy()}).drop_duplicates()
    qst = qday.groupby("q", sort=False)["d"].agg(["min", "max", "nunique"])
    for col, name in [("min", "query_first_day"), ("max", "query_last_day"), ("nunique", "query_n_days")]:
        arr = np.zeros(q_uniq_n, dtype=np.float32)
        arr[qst.index.to_numpy()] = qst[col].to_numpy(dtype=np.float32)
        add(name, arr[q_codes])
    add("query_day_span", feats["query_last_day"] - feats["query_first_day"])

    c_codes, c_uniq_n = _map_codes(df["category"])
    c_count = np.bincount(c_codes, minlength=c_uniq_n).astype(np.float32)
    add("category_count", c_count[c_codes])
    add("log_category_count", np.log1p(c_count[c_codes]))
    l_codes, l_uniq_n = _map_codes(df["location_id"])
    l_count = np.bincount(l_codes, minlength=l_uniq_n).astype(np.float32)
    add("location_count", l_count[l_codes])
    add("log_location_count", np.log1p(l_count[l_codes]))
    loc_price_median = df.groupby("location_id")["price"].transform("median").to_numpy(dtype=np.float64)
    add("price_vs_location_median", log_price - np.log1p(np.clip(loc_price_median, 0, None)).astype(np.float32))
    loc_pctr_mean = df.groupby("location_id")["pctr"].transform("mean").to_numpy(dtype=np.float32)
    add("pctr_vs_location_mean", pctr - loc_pctr_mean)

    # контекст категории и локации
    print("  category context features", flush=True)
    cat_price_median = df.groupby("category")["price"].transform("median").to_numpy(dtype=np.float64)
    add("category_price_median", np.log1p(np.clip(cat_price_median, 0, None)))
    add("price_vs_category_median", log_price - np.log1p(np.clip(cat_price_median, 0, None)).astype(np.float32))
    cat_age_median = df.groupby("category")["item_age_days"].transform("median").to_numpy(dtype=np.float32)
    add("category_age_median", np.log1p(np.clip(cat_age_median, 0, None)))
    add("age_vs_category_median", log_age - np.log1p(np.clip(cat_age_median, 0, None)))
    qcats = pd.DataFrame({"q": q_codes, "c": c_codes}).drop_duplicates().groupby("q", sort=False).size()
    query_n_cats = np.zeros(q_uniq_n, dtype=np.float32)
    query_n_cats[qcats.index.to_numpy()] = qcats.to_numpy(dtype=np.float32)
    add("query_n_categories", query_n_cats[q_codes])
    add("price_pct_in_category", pd.Series(log_price).groupby(c_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    add("age_pct_in_category", pd.Series(log_age).groupby(c_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))
    add("pctr_pct_in_category", pd.Series(pctr).groupby(c_codes).rank(pct=True, method="average").to_numpy(dtype=np.float32))

    # target encoding по прошлым дням
    print("  time-aware target encodings", flush=True)
    cl_codes, cl_uniq_n = _map_codes(c_codes.astype(np.int64) * l_uniq_n + l_codes)
    _add_target_encodings(
        df,
        feats,
        add,
        [
            ("query", q_codes, q_uniq_n, 10.0),
            ("item", i_codes, i_uniq_n, 20.0),
            ("category", c_codes, c_uniq_n, 20.0),
            ("location", l_codes, l_uniq_n, 20.0),
            ("catloc", cl_codes, cl_uniq_n, 50.0),
        ],
    )

    if use_text:
        # текстовое сходство и длины
        print("  text features", flush=True)
        text_feats = _text_similarity_features(df["query"], df["title"])
        for key, value in text_feats.items():
            add(key, value)
        for base in ["word_cos", "char_cos"]:
            mx = _group_array_stat(feats[base].astype(np.float64), g, n_groups, "max").astype(np.float32)
            add(f"{base}_group_max", mx)
            add(f"{base}_minus_max", feats[base] - mx)
        add("len_chars_diff", feats["t_len_chars"] - feats["q_len_chars"])
        add("len_words_diff", feats["t_len_words"] - feats["q_len_words"])
        add("len_chars_ratio", feats["t_len_chars"] / np.maximum(feats["q_len_chars"], 1.0))

    # ранги и взаимодействия
    print("  group-relative ranks and interactions", flush=True)

    def add_rank(name: str) -> None:
        if name not in feats:
            return
        ranks = pd.Series(feats[name]).groupby(g).rank(pct=True, method="average")
        add(f"{name}_rank", ranks.to_numpy(dtype=np.float32))

    rank_names = [
        "word_cos", "char_cos", "word_t_cov", "char_t_cov",
        "item_te", "item_action_te", "location_te", "catloc_te",
        "price_vs_user_logcat_median_7d", "log_user_item_views",
        "item_count", "item_n_searches", "pctr_item_mean", "pctr_vs_item_mean",
        "price_vs_location_median", "pctr_vs_location_mean",
        "title_count", "query_title_count", "query_item_count", "pctr_vs_query_mean",
    ]
    for name in rank_names:
        add_rank(name)

    def group_std(values: np.ndarray) -> np.ndarray:
        cnt = np.bincount(g, minlength=n_groups).astype(np.float64)
        s1 = np.bincount(g, weights=values.astype(np.float64), minlength=n_groups)
        s2 = np.bincount(g, weights=values.astype(np.float64) ** 2, minlength=n_groups)
        mean = s1 / np.maximum(cnt, 1.0)
        var = s2 / np.maximum(cnt, 1.0) - mean * mean
        return np.sqrt(np.maximum(var, 0.0))[g].astype(np.float32)

    add("pctr_group_std", group_std(pctr))
    add("log_price_group_std", group_std(log_price))
    if "word_cos" in feats:
        add("word_cos_group_std", group_std(feats["word_cos"]))
        add("char_cos_group_std", group_std(feats["char_cos"]))

    pctr_rank = feats["pctr_rank"]
    for other in ["word_cos_rank", "char_cos_rank", "log_price_rank", "item_te_rank",
                  "location_te_rank", "catloc_te_rank", "log_age_rank"]:
        if other in feats:
            add(f"pctr_x_{other}", pctr_rank * feats[other])
            add(f"pctr_minus_{other}", pctr_rank - feats[other])
    if "word_cos_rank" in feats and "log_price_rank" in feats:
        add("word_cos_x_price_rank", feats["word_cos_rank"] * feats["log_price_rank"])
    if "char_cos_rank" in feats and "log_price_rank" in feats:
        add("char_cos_x_price_rank", feats["char_cos_rank"] * feats["log_price_rank"])
    if "user_item_viewed" in feats:
        add("user_item_viewed_x_pctr_rank", feats["user_item_viewed"] * pctr_rank)

    feature_names = list(feats.keys())
    # матрица float32 для моделей
    X = np.empty((n_rows, len(feature_names)), dtype=np.float32)
    for j, name in enumerate(feature_names):
        X[:, j] = feats[name]

    meta = df[["search_id", "item_id", "day", TARGET, "is_test"]].copy()
    meta["group"] = g
    return X, feature_names, meta


def save_features(name: str, X: np.ndarray, feature_names: list[str], meta: pd.DataFrame) -> None:
    """сохраняет матрицу признаки и метаданные"""
    out = FEATURES_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X.npy", X)
    (out / "features.json").write_text(json.dumps(feature_names), encoding="utf-8")
    meta.to_pickle(out / "meta.pkl")


def load_features(name: str) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """загружает кэш признаков"""
    out = FEATURES_DIR / name
    X = np.load(out / "X.npy")
    feature_names = json.loads((out / "features.json").read_text(encoding="utf-8"))
    meta = pd.read_pickle(out / "meta.pkl")
    return X, feature_names, meta
