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
from sklearn.model_selection import TimeSeriesSplit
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

TSCV = TimeSeriesSplit(n_splits=3, test_size=21)

FEATURE_COLS = [
    "y_lag_0",
    "target_lag_2",
    "target_diff_1",
    "target_week_sin",
    "target_week_cos",
    "ws_орви",
    "ws_грипп",
    "ws_орви_surge",
    "ws_орви_diff_1",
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
    data["ws_орви_diff_1"] = data["ws_орви"].diff(1)

    keep_cols = ["дата_начала", "target_date", "target_y"] + FEATURE_COLS
    return data[keep_cols].dropna().reset_index(drop=True)

def tune_random_forest(train_df: pd.DataFrame, train_val_df: pd.DataFrame):
    """Подбор Random Forest по TimeSeriesSplit строго до Test (финальный n_estimators=500)."""
    best_mae = float("inf")
    best_cfg = None

    for crit in ["squared_error", "absolute_error"]:
        for max_depth in [2, 3, 4]:
            for min_leaf in [2, 4, 6]:
                fold_maes = []
                for tr_i, va_i in TSCV.split(train_val_df):
                    rf = RandomForestRegressor(
                        criterion=crit,
                        n_estimators=250,
                        max_depth=max_depth,
                        min_samples_leaf=min_leaf,
                        max_features=0.5,
                        random_state=42,
                        n_jobs=-1,
                    )
                    rf.fit(train_val_df.iloc[tr_i][FEATURE_COLS], train_val_df.iloc[tr_i]["target_y"])
                    fold_maes.append(mean_absolute_error(
                        train_val_df.iloc[va_i]["target_y"],
                        rf.predict(train_val_df.iloc[va_i][FEATURE_COLS]),
                    ))
                cv_mae = float(np.mean(fold_maes))
                if cv_mae < best_mae:
                    best_mae = cv_mae
                    best_cfg = (crit, max_depth, min_leaf)

    crit, max_depth, min_leaf = best_cfg
    kw = dict(
        criterion=crit,
        n_estimators=500,
        max_depth=max_depth,
        min_samples_leaf=min_leaf,
        max_features=0.5,
        random_state=42,
        n_jobs=-1,
    )
    rf_tr = RandomForestRegressor(**kw).fit(train_df[FEATURE_COLS], train_df["target_y"])
    rf_full = RandomForestRegressor(**kw).fit(train_val_df[FEATURE_COLS], train_val_df["target_y"])
    crit_tag = "abs" if crit == "absolute_error" else "mse"
    return rf_tr, rf_full, f"{crit_tag}, depth={max_depth}, leaf={min_leaf}"


def tune_gradient_boosting(train_df: pd.DataFrame, train_val_df: pd.DataFrame):
    """Подбор Gradient Boosting по TimeSeriesSplit строго до Test."""
    best_mae = float("inf")
    best_cfg = None

    for loss_name in ["absolute_error", "huber"]:
        loss_kwargs = {"alpha": 0.85} if loss_name == "huber" else {}
        for max_depth in [2, 3]:
            for n_est in [100, 180]:
                for lr in [0.015, 0.03, 0.055, 0.08]:
                    for min_leaf in [2, 4, 7]:
                        fold_maes = []
                        for tr_i, va_i in TSCV.split(train_val_df):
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
                            gb.fit(train_val_df.iloc[tr_i][FEATURE_COLS], train_val_df.iloc[tr_i]["target_y"])
                            fold_maes.append(mean_absolute_error(
                                train_val_df.iloc[va_i]["target_y"],
                                gb.predict(train_val_df.iloc[va_i][FEATURE_COLS]),
                            ))
                        cv_mae = float(np.mean(fold_maes))
                        if cv_mae < best_mae:
                            best_mae = cv_mae
                            best_cfg = (loss_name, max_depth, n_est, lr, min_leaf)

    loss_name, max_depth, n_est, lr, min_leaf = best_cfg
    loss_kwargs = {"alpha": 0.85} if loss_name == "huber" else {}
    kw = dict(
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
    gb_tr = GradientBoostingRegressor(**kw).fit(train_df[FEATURE_COLS], train_df["target_y"])
    gb_full = GradientBoostingRegressor(**kw).fit(train_val_df[FEATURE_COLS], train_val_df["target_y"])
    return gb_tr, gb_full, f"{loss_name}, d={max_depth}, n={n_est}, lr={lr}, leaf={min_leaf}"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
print(f"Признаков в Модели 3: {len(FEATURE_COLS)} (5 AR/сезонность + {len(FEATURE_COLS) - 5} ключевых Wordstat)")

all_metrics = []
test_predictions = {}
imp_h1 = None

ar_cols = FEATURE_COLS[:5]

for h in HORIZONS:
    sup = make_supervised_for_horizon(df, h)
    train_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= TRAIN_END)].reset_index(drop=True)
    val_df = sup[(sup["target_date"] >= VAL_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    train_val_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    test_df = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)].reset_index(drop=True)

    rf_tr, rf_full, rf_params = tune_random_forest(train_df, train_val_df)
    gb_tr, gb_full, gb_params = tune_gradient_boosting(train_df, train_val_df)

    for model_name, m_tr, m_full, params_str in [
        ("Random Forest (с Wordstat)", rf_tr, rf_full, rf_params),
        ("Gradient Boosting (с Wordstat)", gb_tr, gb_full, gb_params),
    ]:
        for split_name, part, model_obj in [
            ("Train", train_df, m_tr),
            ("Validation", val_df, m_tr),
            ("Test", test_df, m_full),
        ]:
            m = calc_metrics(part["target_y"], model_obj.predict(part[FEATURE_COLS]))
            all_metrics.append({
                "Модель": model_name,
                "Горизонт_нед": h,
                "Выборка": split_name,
                "Params": params_str,
                **m,
            })

    ar_model = LinearRegression().fit(train_val_df[ar_cols], train_val_df["target_y"])
    test_predictions[h] = pd.DataFrame({
        "target_date": pd.to_datetime(test_df["target_date"]),
        "fact": test_df["target_y"].values,
        "baseline_ar": ar_model.predict(test_df[ar_cols]),
        "rf": rf_full.predict(test_df[FEATURE_COLS]),
        "gb": gb_full.predict(test_df[FEATURE_COLS]),
    })

    if h == 1:
        imp_h1 = pd.DataFrame({
            "feature": FEATURE_COLS,
            "rf_importance": rf_full.feature_importances_,
            "gb_importance": gb_full.feature_importances_,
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