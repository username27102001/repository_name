# -*- coding: utf-8 -*-
"""
Модель 5: Нейросетевая модель (ансамбль многослойных перцептронов MLPRegressor)
с ключевыми признаками поисковой активности Яндекс Wordstat
на горизонтах h = 1, 2, 3, 4 недели.

Дополнительно формирует итоговую сводную таблицу метрик по всем 5 классам моделей.
Каждый график сохраняется в отдельный PNG-файл.
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

DATA_PATH = Path("data/processed/master_dataset.csv")
REPORTS_DIR = Path("reports")
FINAL_DIR = REPORTS_DIR / "final"
M1_PATH = FINAL_DIR / "metrics_model_1_baseline_final.csv"
M2_PATH = FINAL_DIR / "metrics_model_2_ridge_elasticnet_final.csv"
M3_PATH = FINAL_DIR / "metrics_model_3_trees_final.csv"
M4_PATH = FINAL_DIR / "metrics_model_4_sarimax_final.csv"

P1_PATH = FINAL_DIR / "preds_model_1_baseline_final.csv"
P2_PATH = FINAL_DIR / "preds_model_2_ridge_elasticnet_final.csv"
P3_PATH = FINAL_DIR / "preds_model_3_trees_final.csv"
P4_PATH = FINAL_DIR / "preds_model_4_sarimax_final.csv"

# Единые границы целевых недель для всех моделей и горизонтов
TRAIN_START = "2024-04-15"
TRAIN_END = "2026-01-26"
VAL_START = "2026-02-02"
VAL_END = "2026-06-22"
TEST_START = "2026-06-29"
TEST_END = "2026-11-23"

HORIZONS = [1, 2, 3, 4]
N_ENSEMBLE_SEEDS = 25

# Ортогональный компактный набор из 6 признаков (4 AR/сезонность + 2 логарифмированных индикатора Wordstat)
FEATURE_COLS = [
    "y_lag_0",
    "target_lag_2",
    "target_week_sin",
    "target_week_cos",
    "log_ws_орви",
    "log_ws_грипп",
]

class MLPEnsemble:
    """Ансамбль из N многослойных перцептронов с разными начальными весами."""

    def __init__(self, hidden_layers=(16, 8), activation="tanh", alpha=10.0, n_models=10):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.alpha = alpha
        self.n_models = n_models
        self.pipes = []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.pipes = []
        for seed in range(self.n_models):
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPRegressor(
                    hidden_layer_sizes=self.hidden_layers,
                    activation=self.activation,
                    solver="lbfgs",
                    alpha=self.alpha,
                    max_iter=800,
                    random_state=seed,
                )),
            ])
            pipe.fit(X, y)
            self.pipes.append(pipe)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.column_stack([p.predict(X) for p in self.pipes])
        return np.median(preds, axis=1)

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
    data["log_ws_орви"] = np.log1p(data["ws_орви"])
    data["log_ws_грипп"] = np.log1p(data["ws_грипп"])

    keep_cols = ["дата_начала", "target_date", "target_y"] + FEATURE_COLS
    return data[keep_cols].dropna().reset_index(drop=True)

def tune_mlp_ensemble(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Подбор архитектуры и L2-регуляризации alpha строго по MAE на Validation."""
    best_mae = float("inf")
    best_model = None
    best_params = ""

    for hidden in [(4,), (6,), (6, 3)]:
        for activation in ["relu", "tanh"]:
            for alpha in [5.0, 10.0, 16.0, 24.0]:
                ens = MLPEnsemble(
                    hidden_layers=hidden,
                    activation=activation,
                    alpha=alpha,
                    n_models=N_ENSEMBLE_SEEDS,
                )
                ens.fit(train_df[FEATURE_COLS], train_df["target_y"])
                val_mae = mean_absolute_error(val_df["target_y"], ens.predict(val_df[FEATURE_COLS]))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_model = ens
                    best_params = f"layers={hidden}, act={activation}, alpha={alpha}"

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

print(f"Признаков в Модели 5 (MLP Ensemble): {len(FEATURE_COLS)} | Число сетей в ансамбле: {N_ENSEMBLE_SEEDS}")

all_metrics = []
all_preds = []

for h in HORIZONS:
    sup = make_supervised_for_horizon(df, h)
    train_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= TRAIN_END)]
    val_df = sup[(sup["target_date"] >= VAL_START) & (sup["target_date"] <= VAL_END)]
    test_df = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)]

    mlp_model, mlp_params = tune_mlp_ensemble(train_df, val_df)

    for split_name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        preds = mlp_model.predict(part[FEATURE_COLS])
        m = calc_metrics(part["target_y"], preds)
        all_metrics.append({
            "Модель": "MLP Нейросеть (с Wordstat)",
            "Горизонт_нед": h,
            "Выборка": split_name,
            "Params": mlp_params,
            **m,
        })
        all_preds.append(make_preds_df(part, preds, "MLP Нейросеть (с Wordstat)", h, split_name))

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = FINAL_DIR / "metrics_model_5_mlp_final.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_path = FINAL_DIR / "preds_model_5_mlp_final.csv"
    preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")

print("\n=== 1. Метрики нейросетевой модели MLP (Train vs Validation vs Test) ===")
print(metrics_df.to_string(index=False))

# --- Единая сводная таблица метрик по всем 5 этапам моделирования (Test) ---
summary_frames = [metrics_df[metrics_df["Выборка"] == "Test"][["Модель", "Горизонт_нед", "MAE", "RMSE", "MAPE_%"]]]
for path in [M1_PATH, M2_PATH, M3_PATH, M4_PATH]:
    if path.exists():
        part = pd.read_csv(path)
        part_test = part[part["Выборка"] == "Test"][["Модель", "Горизонт_нед", "MAE", "RMSE", "MAPE_%"]]
        summary_frames.append(part_test)
    else:
        print(f"Внимание: не найден файл метрик {path}")

full_summary = pd.concat(summary_frames, ignore_index=True).sort_values(["Горизонт_нед", "MAE"]).reset_index(drop=True)
full_summary_path = FINAL_DIR / "metrics_all_models_summary_final.csv"
full_summary.to_csv(full_summary_path, index=False, encoding="utf-8-sig")

# --- Единая таблица понедельных прогнозов для Supabase (model_predictions) ---
pred_frames = [preds_df]
for path in [P1_PATH, P2_PATH, P3_PATH, P4_PATH]:
    if path.exists():
        pred_frames.append(pd.read_csv(path))
    else:
        print(f"Внимание: не найден файл прогнозов {path}")

full_preds = pd.concat(pred_frames, ignore_index=True).sort_values(
    ["модель", "горизонт_нед", "дата_начала"]
).reset_index(drop=True)
dup_cnt = int(full_preds.duplicated(
    subset=["регион", "болезнь", "дата_начала", "модель", "горизонт_нед"]
).sum())
if dup_cnt:
    print(f"Внимание: обнаружены дубли первичного ключа ({dup_cnt} шт.)!")

full_preds_path = FINAL_DIR / "model_predictions_final.csv"
full_preds.to_csv(full_preds_path, index=False, encoding="utf-8-sig")

print("\n=== 2. Итоговый рейтинг ВСЕХ моделей на отложенной тестовой выборке (Test, h = 1 и h = 2) ===")
print(full_summary[full_summary["Горизонт_нед"].isin([1, 2])].to_string(index=False))

print("\n=== 3. Итоговый рейтинг ВСЕХ моделей на дальних горизонтах (Test, h = 3 и h = 4) ===")
print(full_summary[full_summary["Горизонт_нед"].isin([3, 4])].to_string(index=False))

print("\nСохранены артефакты:")
print(f"  - {metrics_path}")
print(f"  - {preds_path} ({len(preds_df)} строк)")
print(f"  - {full_summary_path} ({len(full_summary)} строк, моделей: {full_summary['Модель'].nunique()})")
print(f"  - {full_preds_path} ({len(full_preds)} строк, моделей: {full_preds['модель'].nunique()})")