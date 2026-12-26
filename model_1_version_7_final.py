# -*- coding: utf-8 -*-
"""
Модель 1: Базовые модели (Baseline) для прогнозирования заболеваемости ОРВИ и гриппом
на горизонтах h = 1, 2, 3, 4 недели без использования поисковых запросов Яндекс Wordstat.

Варианты baseline:
  1) Naive (инерционный прогноз): y_hat(t + h) = y(t)
  2) Baseline AR (авторегрессия по истории заболеваемости + сезонность)

Метрики качества: MAE, RMSE, MAPE (%).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/master_dataset.csv")
REPORTS_DIR = Path("reports")
FINAL_DIR = REPORTS_DIR / "final"

# Границы целевых недель (единые для всех горизонтов h = 1..4)
TRAIN_START = "2024-04-15"
TRAIN_END = "2026-01-26"
VAL_START = "2026-02-02"
VAL_END = "2026-06-22"
TEST_START = "2026-06-29"
TEST_END = "2026-11-23"

HORIZONS = [1, 2, 3, 4]

def calc_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Средняя абсолютная процентная ошибка MAPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)

def calc_metrics(y_true, y_pred) -> dict:
    """Расчёт MAE, RMSE и MAPE."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE_%": round(calc_mape(y_true, y_pred), 2),
    }

def make_supervised_for_horizon(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """
    Формирует выборку (X_t, y_{t+h}) для горизонта h недель без утечки из будущего.
    Признаки берутся на неделе t, целевая переменная — на неделе t + h.
    """
    data = df.copy()

    # Целевая переменная и её дата на горизонте t + h
    data["target_y"] = data["показатель_область"].shift(-h)
    data["target_date"] = data["дата_начала"].shift(-h)

    # Календарная сезонность (1-я и 2-я гармоники) известна заранее
    data["week_sin2"] = 2.0 * data["week_sin"] * data["week_cos"]
    data["week_cos2"] = data["week_cos"] ** 2 - data["week_sin"] ** 2
    data["target_week_sin"] = data["week_sin"].shift(-h)
    data["target_week_cos"] = data["week_cos"].shift(-h)
    data["target_week_sin2"] = data["week_sin2"].shift(-h)
    data["target_week_cos2"] = data["week_cos2"].shift(-h)

    # Переименовываем текущий показатель недели t в явный признак y_lag_0
    data["y_lag_0"] = data["показатель_область"]

    feature_cols = [
        "y_lag_0",
        "target_lag_1",
        "target_lag_2",
        "target_lag_3",
        "target_lag_4",
        "target_roll_mean_2",
        "target_roll_mean_4",
        "target_diff_1",
        "target_week_sin",
        "target_week_cos",
        "target_week_sin2",
        "target_week_cos2",
    ]

    keep_cols = ["дата_начала", "target_date", "target_y"] + feature_cols
    supervised = data[keep_cols].dropna().reset_index(drop=True)
    return supervised

FINAL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
REGION = str(df["регион"].iloc[0])
DISEASE = str(df["болезнь"].iloc[0])

def make_preds_df(part: pd.DataFrame, y_pred, model_name: str, h: int, split_name: str) -> pd.DataFrame:
    return pd.DataFrame({
        "дата_начала": pd.to_datetime(part["target_date"]).dt.strftime("%Y-%m-%d").values,
        "дата_базы": pd.to_datetime(part["дата_начала"]).dt.strftime("%Y-%m-%d").values,
        "регион": REGION,
        "болезнь": DISEASE,
        "модель": model_name,
        "горизонт_нед": int(h),
        "выборка": split_name,
        "факт": part["target_y"].astype(float).values,
        "прогноз": np.asarray(y_pred, dtype=float),
    })

feature_cols_by_h = {
    1: ["y_lag_0", "target_lag_2", "target_diff_1", "target_week_sin", "target_week_cos"],
    2: ["y_lag_0", "target_lag_2", "target_diff_1", "target_week_sin", "target_week_cos"],
    3: ["y_lag_0", "target_roll_mean_4", "target_week_sin", "target_week_cos"],
    4: ["y_lag_0", "target_roll_mean_4", "target_week_sin", "target_week_cos"],
}

alpha_grid = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 80.0]
tscv = TimeSeriesSplit(n_splits=3, test_size=21)

all_metrics = []
all_preds = []

for h in HORIZONS:
    base_cols = feature_cols_by_h[h]
    sup = make_supervised_for_horizon(df, h)

    train_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= TRAIN_END)].reset_index(drop=True)
    val_df = sup[(sup["target_date"] >= VAL_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    train_val_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    test_df = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)].reset_index(drop=True)

    # 1. Naive Baseline: y_hat(t + h) = y(t)
    for split_name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        preds_naive = part["y_lag_0"].values
        m_naive = calc_metrics(part["target_y"], preds_naive)
        all_metrics.append({
            "Модель": "Naive (y_t)",
            "Горизонт_нед": h,
            "Выборка": split_name,
            "Params": "-",
            **m_naive,
        })
        all_preds.append(make_preds_df(part, preds_naive, "Naive (y_t)", h, split_name))

    # 2. Baseline AR: подбор (use_harm2, alpha) по TimeSeriesSplit строго до Test
    best_cv_mae = float("inf")
    best_alpha, best_cols, best_harm2 = None, None, False
    for use_harm2 in [False, True]:
        cand_cols = base_cols + (["target_week_sin2", "target_week_cos2"] if use_harm2 else [])
        for cand_alpha in alpha_grid:
            fold_maes = []
            for tr_i, va_i in tscv.split(train_val_df):
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("model", Ridge(alpha=cand_alpha, random_state=42)),
                ])
                pipe.fit(train_val_df.iloc[tr_i][cand_cols], train_val_df.iloc[tr_i]["target_y"])
                fold_maes.append(mean_absolute_error(
                    train_val_df.iloc[va_i]["target_y"],
                    pipe.predict(train_val_df.iloc[va_i][cand_cols]),
                ))
            cv_mae = float(np.mean(fold_maes))
            if cv_mae < best_cv_mae:
                best_cv_mae = cv_mae
                best_alpha = cand_alpha
                best_cols = cand_cols
                best_harm2 = use_harm2

    params_str = f"alpha={best_alpha}, harm2={best_harm2}"
    # Честная out-of-sample проверка на Validation (обучение только на Train)
    model_ar_tr = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=best_alpha, random_state=42))])
    model_ar_tr.fit(train_df[best_cols], train_df["target_y"])
    # Финальная модель на Train + Validation для прогноза на отложенный Test
    model_ar_full = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=best_alpha, random_state=42))])
    model_ar_full.fit(train_val_df[best_cols], train_val_df["target_y"])

    for split_name, part, mdl in [
        ("Train", train_df, model_ar_tr),
        ("Validation", val_df, model_ar_tr),
        ("Test", test_df, model_ar_full),
    ]:
        preds_ar = mdl.predict(part[best_cols])
        m_ar = calc_metrics(part["target_y"], preds_ar)
        all_metrics.append({
            "Модель": "Baseline AR (без Wordstat)",
            "Горизонт_нед": h,
            "Выборка": split_name,
            "Params": params_str,
            **m_ar,
        })
        all_preds.append(make_preds_df(part, preds_ar, "Baseline AR (без Wordstat)", h, split_name))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = FINAL_DIR / "metrics_model_1_baseline_final.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_path = FINAL_DIR / "preds_model_1_baseline_final.csv"
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")

print("=== 1. Сводная таблица ошибок на отложенной тестовой выборке (Test) ===")
test_summary = metrics_df[metrics_df["Выборка"] == "Test"].sort_values(["Горизонт_нед", "Модель"])
print(test_summary.to_string(index=False))

print("\n=== 2. Проверка переобучения Baseline AR (Train vs Validation vs Test) ===")
ar_summary = metrics_df[metrics_df["Модель"] == "Baseline AR (без Wordstat)"]
print(ar_summary.to_string(index=False))

print("\nАртефакты сохранены:")
print(f"  - {metrics_path}")
print(f"  - {preds_path} ({len(preds_df)} строк)")