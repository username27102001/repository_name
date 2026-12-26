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
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/master_dataset.csv")
BASELINE_METRICS_PATH = Path("reports/metrics_model_1_baseline.csv")
M2_METRICS_PATH = Path("reports/metrics_model_2_ridge_lasso.csv")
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

# Компактный набор из 16 признаков (10 AR/сезонность + 6 ключевых признаков Wordstat)
FEATURE_COLS = [#0,1
    "y_lag_0",#0,1
    "target_lag_1",#0,1
    "target_lag_2",#0,1
    "target_lag_3",#0,1
    "target_lag_4",#0,1
    "target_roll_mean_2",#0,1
    "target_roll_mean_4",#0,1
    "target_diff_1",#0,1
    "target_week_sin",#0,1
    "target_week_cos",#0,1
    "ws_орви",#0,1
    "ws_орви_lag_1",#0,1
    "ws_боль_в_горле",#0,1
    "ws_насморк",#0,1
    "ws_кашель",#0,1
    "ws_сумма",#0,1
]#0,1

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

def tune_random_forest(train_df: pd.DataFrame, val_df: pd.DataFrame):
    """Подбор гиперпараметров Random Forest строго по MAE на Validation."""
    best_mae = float("inf")
    best_model = None
    best_params = ""

    for max_depth in [3, 4, 5, None]:#0,1
        for min_leaf in [2, 3, 5]:#0,1
            rf = RandomForestRegressor(#0,1
                n_estimators=300,#0,1
                max_depth=max_depth,#0,1
                min_samples_leaf=min_leaf,#0,1
                max_features="sqrt",#0,1
                random_state=42,#0,1
                n_jobs=-1,#0,1
            )#0,1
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
    for max_depth in [2, 3]:#1
        for lr in [0.02, 0.04, 0.06]:#1
            for min_leaf in [4, 6]:#1
                gb = GradientBoostingRegressor(#1
                    loss="huber",#1
                    alpha=0.85,#1
                    n_estimators=90,#1
                    learning_rate=lr,#1
                    max_depth=max_depth,#1
                    min_samples_leaf=min_leaf,#1
                    subsample=0.8,#1
                    random_state=42,#1
                )#1
                gb.fit(train_df[FEATURE_COLS], train_df["target_y"])
                val_mae = mean_absolute_error(val_df["target_y"], gb.predict(val_df[FEATURE_COLS]))
                if val_mae < best_mae:
                    best_mae = val_mae
                    best_model = gb
                    best_params = f"depth={max_depth}, lr={lr}, leaf={min_leaf}"

    return best_model, best_params

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
    print(f"Признаков в Модели 3: {len(FEATURE_COLS)} (10 AR/сезонность + {len(FEATURE_COLS) - 10} ключевых Wordstat)")

    all_metrics = []
    test_predictions = {}
    imp_h1 = None

    ar_cols = FEATURE_COLS[:10]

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

        ar_model = LinearRegression().fit(train_df[ar_cols], train_df["target_y"])
        test_predictions[h] = pd.DataFrame({
            "target_date": pd.to_datetime(test_df["target_date"]),
            "fact": test_df["target_y"].values,
            "baseline_ar": ar_model.predict(test_df[ar_cols]),
            "rf": rf_model.predict(test_df[FEATURE_COLS]),
            "gb": gb_model.predict(test_df[FEATURE_COLS]),
        })

        if h == 1:
            imp_h1 = pd.DataFrame({
                "feature": FEATURE_COLS,
                "rf_importance": rf_model.feature_importances_,
                "gb_importance": gb_model.feature_importances_,
            })

    metrics_df = pd.DataFrame(all_metrics)
    metrics_path = REPORTS_DIR / "metrics_model_3_trees.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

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
        m2_lasso = m2_df[(m2_df["Выборка"] == "Test") & (m2_df["Модель"] == "Lasso (с Wordstat)")].copy()
        m2_lasso["Params"] = "alpha=" + m2_lasso["Best_alpha"].astype(str)
        frames.append(m2_lasso[["Модель", "Горизонт_нед", "Params", "MAE", "RMSE", "MAPE_%"]])

    comp = pd.concat(frames, ignore_index=True).sort_values(["Горизонт_нед", "MAE"])
    print(comp.to_string(index=False))

    print("\n=== 2. Проверка переобучения на горизонте h = 1 и h = 2 (Train vs Validation vs Test) ===")
    print(metrics_df[metrics_df["Горизонт_нед"].isin([1, 2])].to_string(index=False))

    print("\n=== 3. Важность признаков (Feature Importance, h = 1 неделя) ===")
    imp_sorted = imp_h1.sort_values("rf_importance", ascending=False).round(4)
    print(imp_sorted.to_string(index=False))

    # --- Отдельные графики (строго 1 график на файл) ---
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    saved_figs = []
    for h in [1, 2]:
        fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
        p_df = test_predictions[h]
        m_rf = test_m3[(test_m3["Модель"] == "Random Forest (с Wordstat)") & (test_m3["Горизонт_нед"] == h)].iloc[0]
        m_gb = test_m3[(test_m3["Модель"] == "Gradient Boosting (с Wordstat)") & (test_m3["Горизонт_нед"] == h)].iloc[0]

        ax.plot(p_df["target_date"], p_df["fact"], color="#0f2c59", linewidth=2.3, marker="o", markersize=4.5, label="Факт (Роспотребнадзор)")
        ax.plot(p_df["target_date"], p_df["baseline_ar"], color="#94a3b8", linestyle="--", linewidth=1.6, label="Baseline AR (без Wordstat)")
        ax.plot(p_df["target_date"], p_df["rf"], color="#0f766e", linewidth=2.1, label=f"Random Forest + Wordstat (MAE={m_rf['MAE']}, MAPE={m_rf['MAPE_%']}%)")
        ax.plot(p_df["target_date"], p_df["gb"], color="#7c3aed", linestyle="-.", linewidth=1.9, label=f"Gradient Boosting + Wordstat (MAE={m_gb['MAE']}, MAPE={m_gb['MAPE_%']}%)")

        ax.set_title(f"Test: прогноз заболеваемости на {h} нед. вперёд (Random Forest и Gradient Boosting)", fontsize=11.5)
        ax.set_ylabel("Заболеваемость на 10 тыс. населения", fontsize=10)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=25)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.6, loc="upper left")

        fig.tight_layout()
        out_path = FIG_DIR / f"model_3_forecast_h{h}.png"
        fig.savefig(out_path)
        plt.close(fig)
        saved_figs.append(out_path)

    # Отдельный график важности признаков Random Forest (h = 1)
    imp_plot = imp_h1.sort_values("rf_importance", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
    bar_colors = ["#0f766e" if f.startswith("ws_") else "#1e4e8c" for f in imp_plot["feature"]]
    ax.barh(imp_plot["feature"], imp_plot["rf_importance"], color=bar_colors, height=0.65)
    ax.set_title("Топ-12 признаков модели Random Forest (горизонт h = 1 неделя)\n(бирюзовый — Яндекс Wordstat, синий — авторегрессия и сезонность)", fontsize=10.8)
    ax.set_xlabel("Относительная важность признака (доля снижения ошибки)", fontsize=9.8)
    ax.grid(True, axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    feat_path = FIG_DIR / "model_3_features_h1.png"
    fig.savefig(feat_path)
    plt.close(fig)
    saved_figs.append(feat_path)

    print("\nСохранены отдельные артефакты:")
    print(f"  - {metrics_path}")
    for fp in saved_figs:
        print(f"  - {fp}")

if __name__ == "__main__":
    main()