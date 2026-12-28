# Прогнозирование заболеваемости ОРВИ и гриппом

Проект объединяет еженедельные данные о заболеваемости ОРВИ и гриппом в Ульяновской области со статистикой поисковых запросов Яндекс Wordstat. На основе объединённого датасета обучаются модели для прогноза на 1–4 недели вперёд. Прогнозы и метрики сохраняются в Supabase (PostgreSQL), а Grafana использует эту базу как источник данных для Dashboard.

## Схема работы

```text
Сбор данных (Python)
    → Очистка и подготовка датасета (Python)
    → Обучение и оценка моделей (ML)
    → Формирование CSV с прогнозами и метриками
    → Загрузка в Supabase (PostgreSQL)
    → Dashboard в Grafana
```

## 1. Требования и установка

- Python 3.10+ (рекомендуется Python 3.11).
- Яндекс Wordstat: API-токен для автоматической выгрузки либо ручные CSV/XLSX-выгрузки.
- Проект Supabase с доступом к PostgreSQL.
- Grafana с источником данных PostgreSQL.

Установите зависимости из файла `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Версия `scikit-learn` должна быть не ниже 1.4: в моделях используется функция `root_mean_squared_error`.

## 2. Подготовка данных

Все скрипты запускаются **из корня репозитория** и используют относительные пути. Создайте рабочие каталоги:

```bash
mkdir -p data/raw data/processed reports/final
```

### Быстрый запуск на готовом датасете

В репозитории уже есть подготовленный `master_dataset.csv` в корне. Чтобы сразу перейти к обучению моделей, скопируйте его туда, откуда его читают ML-скрипты:

```bash
cp master_dataset.csv data/processed/master_dataset.csv
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data\raw, data\processed, reports\final | Out-Null
Copy-Item master_dataset.csv data\processed\master_dataset.csv
```

После этого перейдите к разделу [Обучение моделей](#3-обучение-моделей).

### Полный цикл сбора и обработки

**1. Сбор статистики Роспотребнадзора:**

```bash
python collect_rospotrebnadzor_data.py
```

Скрипт собирает недельные сводки и сохраняет `data/raw/flu_ulyanovsk.csv`.

**2. Сбор статистики Яндекс Wordstat:**

Для автоматической выгрузки задайте токен:

```bash
export YANDEX_WORDSTAT_TOKEN="YOUR_WORDSTAT_TOKEN"
python collect_yandex_wordstat_data.py
```

В Windows PowerShell:

```powershell
$env:YANDEX_WORDSTAT_TOKEN = "YOUR_WORDSTAT_TOKEN"
python collect_yandex_wordstat_data.py
```

Без токена скрипт ищет ручные CSV/XLSX-выгрузки Wordstat в `data/raw/wordstat_manual/`. Результат сбора — `data/raw/yandex_wordstat_ulyanovsk.csv`.

**3. Очистка статистики Роспотребнадзора:**

```bash
python clean_rospotrebnadzor_data.py
```

Результат — `data/processed/flu_ulyanovsk_clean.csv` и XLSX-копия. При необходимости после очистки можно отдельно запустить `python fix_rospotrebnadzor_anomalies.py` для точечной коррекции известных аномалий.

**4. Формирование итогового датасета:**

```bash
python build_master_dataset.py
```

Скрипт объединяет очищенные данные Роспотребнадзора и Wordstat, формирует календарные признаки, лаги и скользящие средние и сохраняет `data/processed/master_dataset.csv` и `master_dataset.xlsx`.

В текущей основной цепочке используется Яндекс Wordstat. Файл `google_trends_ulyanovsk.csv` присутствует в репозитории, но не используется скриптом формирования датасета и выбранной последовательностью моделей.

## 3. Обучение моделей

Запускайте скрипты **строго по порядку** из корня репозитория:

```bash
python model_1_version_7_final_2.py
python model_2_version_7_final_2.py
python model_3_version_6_final_2.py
python model_4_version_7_final_2.py
python model_5_version_6_final_2.py
```

Используемые классы моделей:

1. **Baseline AR** — авторегрессия по истории заболеваемости и сезонности, без Wordstat.
2. **Ridge / ElasticNet** — линейные модели с регуляризацией и признаками Wordstat.
3. **Gradient Boosting** — модель на основе деревьев решений.
4. **ARIMAX** — модель временного ряда с внешними факторами Wordstat.
5. **MLP Ensemble** — ансамбль многослойных перцептронов.

Для каждого горизонта `h = 1, 2, 3, 4` рассчитываются MAE, RMSE и MAPE. В скриптах заданы границы Train, Validation и Test; при обновлении периода данных проверьте и измените эти даты в самих файлах моделей.

Последний скрипт формирует итоговые файлы:

- `reports/final/metrics_all_models_summary_final.csv` — сводные метрики моделей на тестовой выборке;
- `reports/final/model_predictions_final.csv` — объединённые прогнозы моделей для Train, Validation и Test.

Промежуточные CSV с результатами отдельных моделей также сохраняются в `reports/final/`. В репозитории есть и другие версии `model_*_version_*.py`; перечисленные выше пять файлов образуют согласованную последовательность и используют совместимые имена промежуточных результатов.

## 4. Supabase (PostgreSQL)

### Создание таблиц

В SQL Editor проекта Supabase выполните:

1. `structure_master_dataset.sql` — создаёт `master_dataset`.
2. `structure_model_predictions.sql` — создаёт `model_predictions_2`.
3. `structure_model_metrics.sql` — создаёт `model_metrics_2`.

`structure_wordstat.sql` дополнительно создаёт `raw_wordstat`; эта таблица не требуется для текущих запросов Dashboard.

### Загрузка данных

1. Импортируйте `data/processed/master_dataset.csv` в `public.master_dataset` через CSV-импорт в Supabase Table Editor. В репозитории нет Python-скрипта для загрузки этой таблицы.
2. Перед запуском двух скриптов загрузки результатов настройте подключение и пути к CSV.

В `model_metrics_to_supabase_2.py` и `model_predictions_to_supabase_2.py` сейчас заданы параметры подключения к БД непосредственно в коде, а `FILE_PATH` содержит локальный абсолютный путь с Windows-компьютера. Замените параметры подключения чтением из переменных окружения, например:

Не храните пароли и API-токены в исходном коде или Git. Перед запуском настройте получение учётных данных из переменных окружения.

```python
import os
DB_USER = os.environ["SUPABASE_DB_USER"]
DB_PASS = os.environ["SUPABASE_DB_PASSWORD"]
DB_HOST = os.environ["SUPABASE_DB_HOST"]
DB_PORT = os.getenv("SUPABASE_DB_PORT", "5432")
DB_NAME = os.getenv("SUPABASE_DB_NAME", "postgres")
```

Также укажите относительные пути:

- `model_metrics_to_supabase_2.py` → `reports/final/metrics_all_models_summary_final.csv`;
- `model_predictions_to_supabase_2.py` → `reports/final/model_predictions_final.csv`.

Параметры host, port, database, user и password возьмите в настройках подключения к PostgreSQL вашего проекта Supabase. В коде уже используется SSL-режим `require`.

Затем выполните:

```bash
python model_metrics_to_supabase_2.py
python model_predictions_to_supabase_2.py
```

> **Внимание:** оба скрипта выполняют `TRUNCATE` своей таблицы перед загрузкой. Это полностью удаляет прежние строки в `model_metrics_2` или `model_predictions_2` и заменяет их новыми. Запускайте скрипты, только если такая полная перезапись ожидаема.

## 5. Grafana Dashboard

1. Добавьте в Grafana источник данных **PostgreSQL** и подключите его к базе Supabase. Используйте параметры подключения проекта и включите SSL `require`.
2. Убедитесь, что заполнены `master_dataset`, `model_predictions_2` и `model_metrics_2`.
3. Создайте переменные Dashboard, используемые SQL-запросами:
   - `$horizon` — горизонт прогноза (`1`, `2`, `3`, `4`);
   - `$model` — одна или несколько моделей;
   - `$split` — выборка (`Train`, `Validation`, `Test`).
4. Добавьте панели и используйте SQL-файлы репозитория как запросы.

Основные SQL-запросы:

| Файл | Назначение |
|---|---|
| `Incidence rates,_Yandex_Wordstat_search_activity.sql` | Заболеваемость и поисковая активность Wordstat из `master_dataset` |
| `Fact_VS_Predict.sql` | Сравнение факта и прогнозов |
| `Remaining_forecast.sql` | Разница между прогнозом и фактом |
| `Compare_MAE,_RMSE,_MAPE.sql` | Сравнение метрик на Test |
| `MAE_matrix_for_all_horizons_h_=_1..4.sql` | MAE по горизонтам 1–4 недели |
| `Ranking_of_models,_ comparison_with_baseline_models.sql` | Рейтинг моделей и сравнение с Baseline AR |
| `KPI_1.sql`, `KPI_2.sql` | KPI лучшей модели и выигрыш относительно Baseline AR |
| `Checking_for_overfitting.sql` | Сравнение Train, Validation и Test |

## 6. Состав репозитория

| Файлы | Назначение |
|---|---|
| `collect_*.py` | Сбор данных Роспотребнадзора и Wordstat |
| `clean_rospotrebnadzor_data.py`, `fix_rospotrebnadzor_anomalies.py` | Очистка и коррекция данных Роспотребнадзора |
| `build_master_dataset.py` | Объединение источников и формирование признаков |
| `model_*_version_*.py` | Версии и эксперименты пяти классов моделей |
| `*_to_supabase_2.py` | Загрузка прогнозов и метрик в PostgreSQL |
| `structure_*.sql` | Создание таблиц БД |
| Остальные `*.sql` | SQL-запросы для Grafana |
| `master_dataset.csv` | Подготовленный датасет в корне репозитория |
| `yandex_wordstat_ulyanovsk.csv` | Исходная выгрузка Wordstat |
| `google_trends_ulyanovsk.csv` | Дополнительная выгрузка Google Trends; текущая цепочка её не использует |

## Важные замечания

- Единого скрипта-оркестратора нет: этапы запускаются командами из этого README.
- Зависимости Python перечислены в `requirements.txt`.
- Подготовленные CSV хранятся в корне репозитория, тогда как скрипты ожидают файлы внутри `data/raw/` и `data/processed/`.
- Загрузка `master_dataset.csv` в Supabase выполняется отдельно через CSV-импорт; Python-скрипты загружают только прогнозы и метрики.
- Не храните API-токены и пароли в Git. Перед запуском проверьте настройки в скриптах загрузки и используйте секреты из переменных окружения.
