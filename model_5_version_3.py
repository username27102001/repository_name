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
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

DATA_PATH = Path("data/processed/master_dataset.csv")
M1_PATH = Path("reports/metrics_model_1_baseline.csv")
M2_PATH = Path("reports/metrics_model_2_ridge_lasso.csv")
M3_PATH = Path("reports/metrics_model_3_trees.csv")
M4_PATH = Path("reports/metrics_model_4_sarimax.csv")
REPORTS_DIR = Path("reports")
FIG_DIR = REPORTS_DIR / "figures"

# Единые границы целевых недель для всех моделей и горизонтов
TRAIN_START = "2024-04-15"
TRAIN_END = "2026-01-26"
VAL_START = "2026-02-02"
VAL_END = "2026-06-22"
TEST_START = "2026-06-29"
TEST_END = "2026-11-23"

HORIZONS = [1, 2, 3, 4]
'''N_ENSEMBLE_SEEDS = 10#0,1'''
N_ENSEMBLE_SEEDS = 20#2

# Компактный набор из 16 признаков (10 AR/сезонность + 6 ключевых признаков Wordstat)
FEATURE_COLS = [#0
    "y_lag_0",#0
    "target_lag_1",#0
    "target_lag_2",#0
    "target_lag_3",#0
    "target_lag_4",#0
    "target_roll_mean_2",#0
    "target_roll_mean_4",#0
    "target_diff_1",#0
    "target_week_sin",#0
    "target_week_cos",#0
    "ws_орви",#0
    "ws_орви_lag_1",#0
    "ws_боль_в_горле",#0
    "ws_насморк",#0
    "ws_кашель",#0
    "ws_сумма",#0
]#0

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
                ("mlp", MLPRegressor(#2
                    hidden_layer_sizes=self.hidden_layers,#2
                    activation=self.activation,#2
                    solver="adam",#2
                    alpha=self.alpha,#2
                    learning_rate_init=0.01,#2
                    max_iter=800,#2
                    early_stopping=True,#2
                    validation_fraction=0.15,#2
                    n_iter_no_change=25,#2
                    random_state=100 + seed,#2
                )),#2
            ])
            pipe.fit(X, y)
            self.pipes.append(pipe)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.column_stack([p.predict(X) for p in self.pipes])
        return np.mean(preds, axis=1)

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

    keep_cols = ["дата_начала", "target_date", "target_y"] + FEATURE_COLS
    return data[keep_cols].dropna().reset_index(drop=True)

def tune_mlp_ensemble(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Подбор архитектуры и L2-регуляризации alpha строго по MAE на Validation."""
    best_mae = float("inf")
    best_model = None
    best_params = ""

    for hidden in [(8,), (12, 6)]:#2
        for activation in ["tanh", "relu"]:#2
            for alpha in [10.0, 25.0, 50.0]:#2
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

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
    print(f"Признаков в Модели 5 (MLP Ensemble): {len(FEATURE_COLS)} | Число сетей в ансамбле: {N_ENSEMBLE_SEEDS}")

    all_metrics = []
    test_predictions = {}
    ar_cols = FEATURE_COLS[:10]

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

        ar_model = LinearRegression().fit(train_df[ar_cols], train_df["target_y"])
        test_predictions[h] = pd.DataFrame({
            "target_date": pd.to_datetime(test_df["target_date"]),
            "fact": test_df["target_y"].values,
            "baseline_ar": ar_model.predict(test_df[ar_cols]),
            "mlp": mlp_model.predict(test_df[FEATURE_COLS]),
        })

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = REPORTS_DIR / "metrics_model_5_mlp.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    print("\n=== 1. Метрики нейросетевой модели MLP (Train vs Validation vs Test) ===")
    print(metrics_df.to_string(index=False))

    # --- Единая сводная таблица по всем 5 этапам моделирования (Test) ---
    summary_frames = [metrics_df[metrics_df["Выборка"] == "Test"][["Модель", "Горизонт_нед", "MAE", "RMSE", "MAPE_%"]]]
    for path in [M1_PATH, M2_PATH, M3_PATH, M4_PATH]:
        if path.exists():
            part = pd.read_csv(path)
            part_test = part[part["Выборка"] == "Test"][["Модель", "Горизонт_нед", "MAE", "RMSE", "MAPE_%"]]
            summary_frames.append(part_test)

    full_summary = pd.concat(summary_frames, ignore_index=True).sort_values(["Горизонт_нед", "MAE"]).reset_index(drop=True)
    full_summary_path = REPORTS_DIR / "metrics_all_models_summary.csv"
    full_summary.to_csv(full_summary_path, index=False, encoding="utf-8-sig")

    print("\n=== 2. Итоговый рейтинг ВСЕХ моделей на отложенной тестовой выборке (Test, h = 1 и h = 2) ===")
    print(full_summary[full_summary["Горизонт_нед"].isin([1, 2])].to_string(index=False))

    print("\n=== 3. Итоговый рейтинг ВСЕХ моделей на дальних горизонтах (Test, h = 3 и h = 4) ===")
    print(full_summary[full_summary["Горизонт_нед"].isin([3, 4])].to_string(index=False))

    # --- Отдельные графики (строго 1 график на файл) ---
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    saved_figs = []
    for h in [1, 2]:
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
        p_df = test_predictions[h]
        m_mlp = metrics_df[(metrics_df["Выборка"] == "Test") & (metrics_df["Горизонт_нед"] == h)].iloc[0]

        ax.plot(p_df["target_date"], p_df["fact"], color="#0f2c59", linewidth=2.3, marker="o", markersize=4.5, label="Факт (Роспотребнадзор)")
        ax.plot(p_df["target_date"], p_df["baseline_ar"], color="#94a3b8", linestyle="--", linewidth=1.6, label="Baseline AR (без Wordstat)")
        ax.plot(p_df["target_date"], p_df["mlp"], color="#db2777", linewidth=2.1, label=f"MLP Нейросеть + Wordstat (MAE={m_mlp['MAE']}, MAPE={m_mlp['MAPE_%']}%)")

        ax.set_title(f"Test: прогноз заболеваемости на {h} нед. вперёд (нейросеть MLP с Яндекс Wordstat)", fontsize=11.5)
        ax.set_ylabel("Заболеваемость на 10 тыс. населения", fontsize=10)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.8, loc="upper left")

        fig.tight_layout()
        out_path = FIG_DIR / f"model_5_forecast_h{h}.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_figs.append(out_path)

    # Отдельный итоговый график: сравнение MAE всех 5 классов моделей на горизонте h = 1
    h1_comp = full_summary[full_summary["Горизонт_нед"] == 1].sort_values("MAE", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=150)
    colors = [
        "#94a3b8" if "без Wordstat" in m or "Naive" in m else "#0f766e"
        for m in h1_comp["Модель"]
    ]
    bars = ax.barh(h1_comp["Модель"], h1_comp["MAE"], color=colors, height=0.62)
    ax.invert_yaxis()
    for bar, val in zip(bars, h1_comp["MAE"]):
        ax.text(val + 0.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=8.8)

    ax.set_xlim(0, max(h1_comp["MAE"]) * 1.15)
    ax.set_title("Итоговое сравнение всех моделей на тестовой выборке (Test, горизонт h = 1 неделя)\n(бирюзовый — с Яндекс Wordstat, серый — без поисковых данных)", fontsize=10.8)
    ax.set_xlabel("MAE — средняя абсолютная ошибка (случаев на 10 тыс. населения)", fontsize=9.8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    comp_path = FIG_DIR / "model_5_all_models_h1_mae.png"
    fig.savefig(comp_path)
    plt.close(fig)
    saved_figs.append(comp_path)

    print("\nСохранены отдельные артефакты:")
    print(f"  - {metrics_path}")
    print(f"  - {full_summary_path}")
    for fp in saved_figs:
        print(f"  - {fp}")

if __name__ == "__main__":
    main()