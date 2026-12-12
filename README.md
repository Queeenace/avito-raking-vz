# Ранжирование объявлений в поиске

Каждая строка описывает один показ объявления. Объявления из одной выдачи имеют общий `search_id`.

- `train.csv.gz` содержит признаки и метку `target`. В `test.csv.gz` есть те же признаки.
- `search_id` и `item_id` это идентификаторы выдачи и объявления. `day` это день показа относительно начала периода.
- `query` это поисковый запрос, `title` это заголовок объявления на момент показа. У отдельных показов текст может быть пропущен. Маркер `[скрыто]` обозначает удалённый фрагмент с контактной информацией или похожей записью.
- `category` это код категории выдачи, `location_id` это код локации объявления. `price` это цена объявления, `item_age_days` это его возраст в днях.
- `pctr` это скор открытия карточки.
- `user_known` обозначает наличие идентификатора покупателя в исходных данных, `user_history_present` обозначает наличие истории просмотров. История охватывает семь полных дней перед днём показа. Для test учитываются только просмотры, совершённые до начала тестового периода.
- `user_views_7d`, `user_item_views_7d`, `user_logcat_views_7d` это количество просмотров всего, этого объявления и объявлений его логической категории.
- `user_logcat_view_share_7d` это доля просмотров в логической категории. `user_item_hours_since_view` и `user_logcat_hours_since_view` это часы с последнего соответствующего просмотра.
- `user_logcat_median_view_price_7d` это медианная цена среди просмотров в логической категории. `price_vs_user_logcat_median_7d` это натуральный логарифм отношения текущей цены к этой медиане.

`target` это вес действия в течение 24 часов после показа. Значение 0 означает отсутствие открытия и контакта, 1 означает открытие карточки без контакта, 3 означает контакт, в том числе если карточку также открыли.

В качестве метрики используется средний NDCG@10 по выдачам с действием. Вклад объявления на позиции i равен `target / log₂(i + 1)`, позиции отсчитываются от единицы. В каждой выдаче сумму вкладов делят на сумму при идеальном порядке. При равном прогнозе выше оказывается объявление с лексикографически меньшим `item_id`.

## Структура проекта

```text
.
├── pyproject.toml
├── configs/
│   ├── features.yaml
│   ├── lgbm_v3.yaml
│   ├── xgb_d9.yaml
│   └── blend_final.yaml
├── data/
│   ├── README.md
│   └── raw/
│       ├── train.csv.gz
│       ├── test.csv.gz
│       └── sample_submission.csv
├── examples/
│   └── packed_sample_submission.csv
├── src/
│   └── avito_ranking/
│       ├── cli.py
│       ├── config.py
│       ├── data.py
│       ├── features.py
│       ├── metric.py
│       ├── build_features.py
│       ├── train.py
│       ├── predict.py
│       ├── blend.py
│       ├── paths.py
│       ├── logging_utils.py
│       └── models/
│           ├── lgbm.py
│           └── xgb.py
├── tests/
│   ├── test_metric.py
│   └── test_features.py
├── artifacts/
│   ├── features/
│   ├── models/
│   ├── predictions/
│   └── submissions/
├── scripts/
│   └── pack_submission.py
└── pack_submission.py
```

## Установка

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## Воспроизведение

```bash
# признаки train+test
python -m avito_ranking.cli build-features --config configs/features.yaml

# валидация на последнем дне train
python -m avito_ranking.cli validate --model lgbm --config configs/lgbm_v3.yaml
python -m avito_ranking.cli validate --model xgb --config configs/xgb_d9.yaml

# финальное обучение на всех днях и прогноз теста
python -m avito_ranking.cli train --model lgbm --config configs/lgbm_v3.yaml
python -m avito_ranking.cli train --model xgb --config configs/xgb_d9.yaml

# бленд прогнозов
python -m avito_ranking.cli blend --config configs/blend_final.yaml

# упаковка ответа для Stepik
python -m avito_ranking.cli pack \
  --submission artifacts/submissions/submission_blend3.csv \
  --candidates data/raw/test.csv.gz \
  --output submission-top10.txt
```

Без установки пакета можно запускать через `PYTHONPATH=src python -m avito_ranking.cli ...`.

## Результат

Финальный ответ лежит в `submission-top10.txt`. На валидации по дню 4 ансамбль LightGBM и XGBoost дал NDCG@10 ≈ 0.3515 против 0.2636 у одного `pctr`.

## Упаковка ответа

```bash
python pack_submission.py artifacts/submissions/submission_blend3.csv \
  --candidates data/raw/test.csv.gz \
  --output submission-top10.txt
```

Текст из `submission-top10.txt` передаётся в шаг проверки решений.
