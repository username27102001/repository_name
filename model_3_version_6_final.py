# -*- coding: utf-8 -*-
"""
Модель 3: Нелинейные ансамбли деревьев решений (Random Forest и Gradient Boosting)
с ключевыми признаками поисковой активности Яндекс Wordstat
на горизонтах h = 1, 2, 3, 4 недели.

Каждый график сохраняется в отдельный PNG-файл.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/master_dataset.csv")
REPORTS_DIR = Path("reports")
FINAL_DIR = REPORTS_DIR / "final"
BASELINE_METRICS_PATH = FINAL_DIR / "metrics_model_1_baseline_final.csv"
M2_METRICS_PATH = FINAL_DIR / "metrics_model_2_ridge_elasticnet_final.csv"

# Единые границы целевых недель для всех моделей и горизонтов
TRAIN_START = "2024-04-15"
TRAIN_END = "2026-01-26"
VAL_START = "2026-02-02"
VAL_END = "2026-06-22"
TEST_START = "2026-06-29"
TEST_END = "2026-11-23"

HORIZONS = [1, 2, 3, 4]

FEATURE_COLS = [
    "y_lag_0",
    "target_lag_2",
    "target_diff_1",
    "target_week_sin",
    "target_week_cos",
    "ws_орви",
    "ws_грипп",
    "ws_орви_surge",
]

def calc_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)

def calc_metrics(y_true, y_pred) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "MAPE_%": round(calc_mape(y_true, y_pred), 2),
    }

def make_supervised_for_horizon(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Формирует выборку (X_t, y_{t+h}) без утечки данных из будущего."""
    data = df.copy()
    data["target_y"] = data["показатель_область"].shift(-h)
    data["target_date"] = data["дата_начала"].shift(-h)
    data["target_week_sin"] = data["week_sin"].shift(-h)
    data["target_week_cos"] = data["week_cos"].shift(-h)
    data["y_lag_0"] = data["показатель_область"]
    ws_roll4 = data["ws_орви"].rolling(4, min_periods=1).mean()
    data["ws_орви_surge"] = data["ws_орви"] / ws_roll4.replace(0, np.nan)

    keep_cols = ["дата_начала", "target_date", "target_y"] + FEATURE_COLS
    return data[keep_cols].dropna().reset_index(drop=True)

def tune_random_forest(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Подбор гиперпараметров Random Forest строго по MAE на Validation."""
    best_mae = float("inf")
    best_model = None
    best_params = ""

    for max_depth in [3, 4, 5]:
        for min_leaf in [3, 4, 5]:
            rf = RandomForestRegressor(
                criterion="squared_error",
                n_estimators=500,
                max_depth=max_depth,
                min_samples_leaf=min_leaf,
                max_features=0.45,
                random_state=42,
                n_jobs=-1,
            )
            rf.fit(train_df[FEATURE_COLS], train_df["target_y"])
            val_mae = mean_absolute_error(val_df["target_y"], rf.predict(val_df[FEATURE_COLS]))
            if val_mae < best_mae:
                best_mae = val_mae
                best_model = rf
                best_params = f"depth={max_depth}, leaf={min_leaf}"

    return best_model, best_params

def tune_gradient_boosting(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Подбор гиперпараметров Gradient Boosting строго по MAE на Validation."""
    best_mae = float("inf")
    best_model = None
    best_params = ""
    for loss_name in ["huber", "absolute_error"]:
        loss_kwargs = {"alpha": 0.9} if loss_name == "huber" else {}
        for max_depth in [2, 3]:
            for n_est in [80, 140]:
                for lr in [0.015, 0.025, 0.04, 0.06]:
                    for min_leaf in [3, 5, 6]:
                        gb = GradientBoostingRegressor(
                            loss=loss_name,
                            n_estimators=n_est,
                            learning_rate=lr,
                            max_depth=max_depth,
                            min_samples_leaf=min_leaf,
                            subsample=0.8,
                            max_features=0.5,
                            random_state=42,
                            **loss_kwargs,
                        )
                        gb.fit(train_df[FEATURE_COLS], train_df["target_y"])
                        val_mae = mean_absolute_error(val_df["target_y"], gb.predict(val_df[FEATURE_COLS]))
                        if val_mae < best_mae:
                            best_mae = val_mae
                            best_model = gb
                            best_params = f"{loss_name}, d={max_depth}, n={n_est}, lr={lr}, leaf={min_leaf}"

    return best_model, best_params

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

print(f"Признаков в Модели 3: {len(FEATURE_COLS)} (5 AR/сезонность + {len(FEATURE_COLS) - 5} ключевых Wordstat)")

all_metrics = []
all_preds = []
imp_h1 = None

ar_cols = FEATURE_COLS[:5]

for h in HORIZONS:
    sup = make_supervised_for_horizon(df, h)
    train_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= TRAIN_END)]
    val_df = sup[(sup["target_date"] >= VAL_START) & (sup["target_date"] <= VAL_END)]
    test_df = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)]

    rf_model, rf_params = tune_random_forest(train_df, val_df)
    gb_model, gb_params = tune_gradient_boosting(train_df, val_df)

    for model_name, model_obj, params_str in [
        ("Random Forest (с Wordstat)", rf_model, rf_params),
        ("Gradient Boosting (с Wordstat)", gb_model, gb_params),
    ]:
        for split_name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
            preds = model_obj.predict(part[FEATURE_COLS])
            m = calc_metrics(part["target_y"], preds)
            all_metrics.append({
                "Модель": model_name,
                "Горизонт_нед": h,
                "Выборка": split_name,
                "Params": params_str,
                **m,
            })
            all_preds.append(make_preds_df(part, preds, model_name, h, split_name))

    if h == 1:
        imp_h1 = pd.DataFrame({
            "feature": FEATURE_COLS,
            "rf_importance": rf_model.feature_importances_,
            "gb_importance": gb_model.feature_importances_,
        })

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = FINAL_DIR / "metrics_model_3_trees_final.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_path = FINAL_DIR / "preds_model_3_trees_final.csv"
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")

print("\n=== 1. Сравнение на отложенной тестовой выборке (Test): Baseline AR vs Lasso vs RF vs GB ===")
test_m3 = metrics_df[metrics_df["Выборка"] == "Test"][["Модель", "Горизонт_нед", "Params", "MAE", "RMSE", "MAPE_%"]].copy()

frames = [test_m3]
if BASELINE_METRICS_PATH.exists():
    b_df = pd.read_csv(BASELINE_METRICS_PATH)
    b_ar = b_df[(b_df["Выборка"] == "Test") & (b_df["Модель"] == "Baseline AR (без Wordstat)")].copy()
    b_ar["Params"] = "-"
    frames.append(b_ar[["Модель", "Горизонт_нед", "Params", "MAE", "RMSE", "MAPE_%"]])

if M2_METRICS_PATH.exists():
    m2_df = pd.read_csv(M2_METRICS_PATH)
    m2_lasso = m2_df[(m2_df["Выборка"] == "Test") & (
        m2_df["Модель"].isin(["Lasso (с Wordstat)", "ElasticNet (с Wordstat)"]))].copy()
    m2_lasso["Params"] = "alpha=" + m2_lasso["Best_alpha"].astype(str)
    frames.append(m2_lasso[["Модель", "Горизонт_нед", "Params", "MAE", "RMSE", "MAPE_%"]])

comp = pd.concat(frames, ignore_index=True).sort_values(["Горизонт_нед", "MAE"])
print(comp.to_string(index=False))

print("\n=== 2. Проверка переобучения на горизонте h = 1 и h = 2 (Train vs Validation vs Test) ===")
print(metrics_df[metrics_df["Горизонт_нед"].isin([1, 2])].to_string(index=False))

print("\n=== 3. Важность признаков (Feature Importance, h = 1 неделя) ===")
imp_sorted = imp_h1.sort_values("rf_importance", ascending=False).round(4)
print(imp_sorted.to_string(index=False))

print("\nСохранены артефакты:")
print(f"  - {metrics_path}")
print(f"  - {preds_path} ({len(preds_df)} строк)")