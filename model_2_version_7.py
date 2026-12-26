# -*- coding: utf-8 -*-
"""
Модель 2: Линейные ML-модели с регуляризацией (Ridge и Lasso)
с добавлением признаков поисковой активности Яндекс Wordstat
на горизонтах h = 1, 2, 3, 4 недели.

Каждый график сохраняется в отдельный PNG-файл.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet, LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/master_dataset.csv")
BASELINE_METRICS_PATH = Path("reports/metrics_model_1_baseline.csv")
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
RIDGE_ALPHAS = [0.5, 1.0, 3.0, 8.0, 15.0, 25.0, 40.0, 60.0, 100.0]
ELASTIC_ALPHAS = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
ELASTIC_L1_RATIOS = [0.1, 0.25, 0.5, 0.75, 0.9]
TSCV = TimeSeriesSplit(n_splits=3, test_size=21)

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

BASE_AR_COLS_BY_H = {
    1: ["y_lag_0", "target_lag_2", "target_week_sin", "target_week_cos"],
    2: ["y_lag_0", "target_lag_2", "target_week_sin", "target_week_cos"],
    3: ["y_lag_0", "target_week_sin", "target_week_cos"],
    4: ["y_lag_0", "target_week_sin", "target_week_cos"],
}


def build_feature_list(h: int, ws_mode: str, use_harm2: bool) -> list[str]:
    cols = BASE_AR_COLS_BY_H[h].copy()
    if use_harm2:
        cols += ["target_week_sin2", "target_week_cos2"]
    if ws_mode == "log":
        cols += ["log_ws_орви", "log_ws_грипп", "log_ws_орви_diff_1", "ws_орви_surge"]
    else:
        cols += ["ws_орви", "log_ws_грипп", "ws_орви_diff_1", "ws_орви_surge"]
    return cols


def make_supervised_for_horizon(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Формирует выборку (X_t, y_{t+h}) с общими строками для raw/log режимов без утечки."""
    data = df.copy()
    data["target_y"] = data["показатель_область"].shift(-h)
    data["target_date"] = data["дата_начала"].shift(-h)
    data["week_sin2"] = 2.0 * data["week_sin"] * data["week_cos"]
    data["week_cos2"] = data["week_cos"] ** 2 - data["week_sin"] ** 2
    data["target_week_sin"] = data["week_sin"].shift(-h)
    data["target_week_cos"] = data["week_cos"].shift(-h)
    data["target_week_sin2"] = data["week_sin2"].shift(-h)
    data["target_week_cos2"] = data["week_cos2"].shift(-h)
    data["y_lag_0"] = data["показатель_область"]
    data["log_ws_орви"] = np.log1p(data["ws_орви"])
    data["log_ws_грипп"] = np.log1p(data["ws_грипп"])
    data["ws_орви_diff_1"] = data["ws_орви"].diff(1)
    data["log_ws_орви_diff_1"] = data["log_ws_орви"].diff(1)
    ws_roll4 = data["ws_орви"].rolling(4, min_periods=1).mean()
    data["ws_орви_surge"] = data["ws_орви"] / ws_roll4.replace(0, np.nan)

    all_cols = list(dict.fromkeys(
        build_feature_list(h, "raw", True) + build_feature_list(h, "log", True)
    ))
    keep_cols = ["дата_начала", "target_date", "target_y"] + all_cols
    return data[keep_cols].dropna().reset_index(drop=True)

def _make_linear_pipe(model_cls, alpha, l1r):
    if model_cls is ElasticNet:
        reg = ElasticNet(alpha=alpha, l1_ratio=l1r, positive=False, max_iter=25000, random_state=42)
    else:
        reg = Ridge(alpha=alpha, random_state=42)
    return Pipeline([("scaler", StandardScaler()), ("model", reg)])

def fit_best_linear_cv(model_cls, alphas, h, train_df, train_val_df):
    """Подбирает alpha, l1_ratio, ws_mode и use_harm2 по TimeSeriesSplit строго до Test."""
    best_cv_mae = float("inf")
    best_cfg = None
    l1_grid = ELASTIC_L1_RATIOS if model_cls is ElasticNet else [None]

    for ws_mode in ["raw", "log"]:
        for use_harm2 in [False, True]:
            f_cols = build_feature_list(h, ws_mode, use_harm2)
            for alpha in alphas:
                for l1r in l1_grid:
                    fold_maes = []
                    for tr_i, va_i in TSCV.split(train_val_df):
                        p = _make_linear_pipe(model_cls, alpha, l1r)
                        p.fit(train_val_df.iloc[tr_i][f_cols], train_val_df.iloc[tr_i]["target_y"])
                        fold_maes.append(mean_absolute_error(
                            train_val_df.iloc[va_i]["target_y"],
                            p.predict(train_val_df.iloc[va_i][f_cols]),
                        ))
                    cv_mae = float(np.mean(fold_maes))
                    if cv_mae < best_cv_mae:
                        best_cv_mae = cv_mae
                        best_cfg = (alpha, l1r, ws_mode, use_harm2, f_cols)

    alpha, l1r, ws_mode, use_harm2, f_cols = best_cfg
    pipe_tr = _make_linear_pipe(model_cls, alpha, l1r).fit(train_df[f_cols], train_df["target_y"])
    pipe_full = _make_linear_pipe(model_cls, alpha, l1r).fit(train_val_df[f_cols], train_val_df["target_y"])
    info = f"ws={ws_mode}, harm2={use_harm2}" + (f", l1={l1r}" if l1r is not None else "")
    return pipe_tr, pipe_full, alpha, info, f_cols

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
print("Модель 2 (v7): подбор raw/log, 1/2 гармоники, ws_орви_diff_1, ws_орви_surge по TimeSeriesSplit")

baseline_df = pd.read_csv(BASELINE_METRICS_PATH) if BASELINE_METRICS_PATH.exists() else pd.DataFrame()

all_metrics = []
test_predictions = {}
coefs_h1 = None

for h in HORIZONS:
    sup = make_supervised_for_horizon(df, h)
    train_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= TRAIN_END)].reset_index(drop=True)
    val_df = sup[(sup["target_date"] >= VAL_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    train_val_df = sup[(sup["target_date"] >= TRAIN_START) & (sup["target_date"] <= VAL_END)].reset_index(drop=True)
    test_df = sup[(sup["target_date"] >= TEST_START) & (sup["target_date"] <= TEST_END)].reset_index(drop=True)

    r_tr, r_full, r_alpha, r_info, r_cols = fit_best_linear_cv(Ridge, RIDGE_ALPHAS, h, train_df, train_val_df)
    e_tr, e_full, e_alpha, e_info, e_cols = fit_best_linear_cv(ElasticNet, ELASTIC_ALPHAS, h, train_df, train_val_df)
    print(f"h={h} | Ridge: alpha={r_alpha}, {r_info} | ElasticNet: alpha={e_alpha}, {e_info}")

    for model_name, p_tr, p_full, alpha, f_cols in [
        ("Ridge (с Wordstat)", r_tr, r_full, r_alpha, r_cols),
        ("ElasticNet (с Wordstat)", e_tr, e_full, e_alpha, e_cols),
    ]:
        for split_name, part, pipe in [
            ("Train", train_df, p_tr),
            ("Validation", val_df, p_tr),
            ("Test", test_df, p_full),
        ]:
            m = calc_metrics(part["target_y"], pipe.predict(part[f_cols]))
            all_metrics.append({
                "Модель": model_name,
                "Горизонт_нед": h,
                "Выборка": split_name,
                "Best_alpha": alpha,
                **m,
            })

    ar_cols = BASE_AR_COLS_BY_H[h]
    ar_model = LinearRegression().fit(train_val_df[ar_cols], train_val_df["target_y"])

    test_predictions[h] = pd.DataFrame({
        "target_date": pd.to_datetime(test_df["target_date"]),
        "fact": test_df["target_y"].values,
        "baseline_ar": ar_model.predict(test_df[ar_cols]),
        "ridge": r_full.predict(test_df[r_cols]),
        "elastic": e_full.predict(test_df[e_cols]),
    })

    if h == 1:
        r_map = dict(zip(r_cols, r_full.named_steps["model"].coef_))
        e_map = dict(zip(e_cols, e_full.named_steps["model"].coef_))
        coefs_h1 = pd.DataFrame({
            "feature": r_cols,
            "ridge_coef": [r_map[c] for c in r_cols],
            "elastic_coef": [e_map.get(c, 0.0) for c in r_cols],
        })

metrics_df = pd.DataFrame(all_metrics)
metrics_path = REPORTS_DIR / "metrics_model_2_ridge_lasso.csv"
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

print("\n=== 1. Сравнение на отложенной тестовой выборке (Test): Baseline AR vs Ridge vs ElasticNet ===")
test_m2 = metrics_df[metrics_df["Выборка"] == "Test"].copy()
if not baseline_df.empty:
    base_ar = baseline_df[
        (baseline_df["Выборка"] == "Test") & (baseline_df["Модель"] == "Baseline AR (без Wordstat)")].copy()
    base_ar["Best_alpha"] = "-"
    comp = pd.concat([base_ar[test_m2.columns], test_m2], ignore_index=True)
    comp = comp.sort_values(["Горизонт_нед", "MAE"])
    print(comp.to_string(index=False))
else:
    print(test_m2.sort_values(["Горизонт_нед", "MAE"]).to_string(index=False))

print("\n=== 2. Проверка переобучения на горизонте h = 1 и h = 2 (Train vs Validation vs Test) ===")
print(metrics_df[metrics_df["Горизонт_нед"].isin([1, 2])].to_string(index=False))

print("\n=== 3. Топ-9 признаков по модулю масштабированного веса (h = 1 неделя) ===")
coefs_h1["abs_ridge"] = coefs_h1["ridge_coef"].abs()
top10 = coefs_h1.sort_values("abs_ridge", ascending=False).head(10)[
    ["feature", "ridge_coef", "elastic_coef"]].round(3)
print(top10.to_string(index=False))

# --- Отдельные графики (по 1 графику на файл) ---
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

saved_figs = []
for h in [1, 2]:
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    p_df = test_predictions[h]
    m_r = test_m2[(test_m2["Модель"] == "Ridge (с Wordstat)") & (test_m2["Горизонт_нед"] == h)].iloc[0]
    m_e = test_m2[(test_m2["Модель"] == "ElasticNet (с Wordstat)") & (test_m2["Горизонт_нед"] == h)].iloc[0]

    ax.plot(p_df["target_date"], p_df["fact"], color="#0f2c59", linewidth=2.3, marker="o", markersize=4.5,
            label="Факт (Роспотребнадзор)")
    ax.plot(p_df["target_date"], p_df["baseline_ar"], color="#94a3b8", linestyle="--", linewidth=1.6,
            label="Baseline AR (без Wordstat)")
    ax.plot(p_df["target_date"], p_df["ridge"], color="#0f766e", linewidth=2.0,
            label=f"Ridge + Wordstat (MAE={m_r['MAE']}, MAPE={m_r['MAPE_%']}%)")
    ax.plot(p_df["target_date"], p_df["elastic"], color="#dc2626", linestyle="-.", linewidth=1.9,
            label=f"ElasticNet + Wordstat (MAE={m_e['MAE']}, MAPE={m_e['MAPE_%']}%)")

    ax.set_title(f"Test: прогноз заболеваемости на {h} нед. вперёд (Ridge и ElasticNet с Яндекс Wordstat)",
                 fontsize=11.5)
    ax.set_ylabel("Заболеваемость на 10 тыс. населения", fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.8, loc="upper left")

    fig.tight_layout()
    out_path = FIG_DIR / f"model_2_forecast_h{h}.png"
    fig.savefig(out_path)
    plt.close(fig)
    saved_figs.append(out_path)

# График 3: Важность признаков для h = 1 (горизонтальная диаграмма весов)
top12 = coefs_h1.sort_values("abs_ridge", ascending=True).tail(12)
fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=150)
colors = ["#0f766e" if v >= 0 else "#dc2626" for v in top12["ridge_coef"]]
ax.barh(top12["feature"], top12["ridge_coef"], color=colors, height=0.65)
ax.axvline(0, color="#334155", linewidth=1.0)
ax.set_title("Топ-12 наиболее значимых признаков модели Ridge (горизонт h = 1 неделя)", fontsize=11.5)
ax.set_xlabel("Стандартизованный коэффициент регрессии", fontsize=10)
ax.grid(True, axis="x", linestyle="--", alpha=0.35)
fig.tight_layout()
feat_fig_path = FIG_DIR / "model_2_features_h1.png"
fig.savefig(feat_fig_path)
plt.close(fig)
saved_figs.append(feat_fig_path)

print("\nСохранены отдельные артефакты:")
print(f"  - {metrics_path}")
for fp in saved_figs:
    print(f"  - {fp}")