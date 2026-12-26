# -*- coding: utf-8 -*-
"""
Модель 4: Классическая модель временных рядов ARIMAX (Statsmodels)
с годовой гармонической сезонностью и экзогенными факторами Яндекс Wordstat
на горизонтах h = 1, 2, 3, 4 недели (режим walk-forward без утечки из будущего).

Каждый график сохраняется в отдельный PNG-файл.
"""

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

DATA_PATH = Path("data/processed/master_dataset.csv")
BASELINE_METRICS_PATH = Path("reports/metrics_model_1_baseline.csv")
M3_METRICS_PATH = Path("reports/metrics_model_3_trees.csv")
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
WS_EXOG_COLS = ["log_ws_орви", "log_ws_грипп"]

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

def walk_forward_arimax(
    y: pd.Series,
    exog: pd.DataFrame,
    dates: pd.Series,
    h: int,
    order: tuple[int, int, int] = (2, 0, 0),
    trend: str = "c",
    fit_end_date: str = TRAIN_END,
) -> pd.DataFrame:
    """Стационарный walk-forward ARIMAX с обучением строго до fit_end_date."""
    fit_mask = (dates >= TRAIN_START) & (dates <= fit_end_date)
    fit_end_idx = int(np.where(fit_mask)[0][-1])

    base_model = SARIMAX(
        y.iloc[: fit_end_idx + 1],
        exog=exog.iloc[: fit_end_idx + 1],
        order=order,
        trend=trend,
        enforce_stationarity=True,
        enforce_invertibility=True,
    )
    fitted_res = base_model.fit(disp=False)

    records = []
    in_sample = fitted_res.fittedvalues
    for idx in range(len(y)):
        d = dates.iloc[idx]
        if TRAIN_START <= d <= fit_end_date:
            records.append({
                "target_date": d,
                "split": "Train" if d <= TRAIN_END else "Validation",
                "fact": float(y.iloc[idx]),
                "pred": float(in_sample.iloc[idx]),
            })

    for tau in range(fit_end_idx + 1, len(y)):
        d = dates.iloc[tau]
        if d > TEST_END:
            break
        origin = tau - h
        if origin < 0:
            continue
        updated_res = fitted_res.apply(y.iloc[: origin + 1], exog=exog.iloc[: origin + 1])
        fc = updated_res.forecast(steps=h, exog=exog.iloc[origin + 1: tau + 1])
        if VAL_START <= d <= VAL_END:
            split_name = "Validation"
        elif TEST_START <= d <= TEST_END:
            split_name = "Test"
        else:
            continue
        records.append({
            "target_date": d,
            "split": split_name,
            "fact": float(y.iloc[tau]),
            "pred": float(fc.iloc[-1]),
        })

    return pd.DataFrame(records)


def cv_arimax_mae(y, exog_raw, ws_cols, dates, h, order, trend):
    """Оценка по двум до-тестовым окнам: осень-зима 2025 и весна 2026."""
    cutoffs = [("2025-09-01", "2025-09-08", "2026-01-26"), (TRAIN_END, VAL_START, VAL_END)]
    maes = []
    for fit_end, eval_start, eval_end in cutoffs:
        fit_mask = dates <= fit_end
        exog = exog_raw.copy()
        if ws_cols:
            sc = StandardScaler().fit(exog.loc[fit_mask, ws_cols])
            exog[ws_cols] = sc.transform(exog[ws_cols])
        fit_end_idx = int(np.where(fit_mask)[0][-1])
        model = SARIMAX(
            y.iloc[: fit_end_idx + 1],
            exog=exog.iloc[: fit_end_idx + 1],
            order=order,
            trend=trend,
            enforce_stationarity=True,
            enforce_invertibility=True,
        ).fit(disp=False)
        eval_idx = np.where((dates >= eval_start) & (dates <= eval_end))[0]
        errs = []
        for tau in eval_idx:
            origin = tau - h
            upd = model.apply(y.iloc[: origin + 1], exog=exog.iloc[: origin + 1])
            fc = upd.forecast(steps=h, exog=exog.iloc[origin + 1: tau + 1])
            errs.append(abs(float(y.iloc[tau]) - float(fc.iloc[-1])))
        maes.append(float(np.mean(errs)))
    return float(np.mean(maes))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
df["log_ws_орви"] = np.log1p(df["ws_орви"])
df["log_ws_грипп"] = np.log1p(df["ws_грипп"])
df["week_sin2"] = 2.0 * df["week_sin"] * df["week_cos"]
df["week_cos2"] = df["week_cos"] ** 2 - df["week_sin"] ** 2
dates = df["дата_начала"]
y = df["показатель_область"].astype(float)

CAND_ORDERS = [((1, 0, 0), "c"), ((2, 0, 0), "c"), ((1, 0, 1), "c"), ((2, 0, 1), "c"), ((1, 0, 0), "n")]
WS_MODES = {"raw": ["ws_орви", "log_ws_грипп"], "log": ["log_ws_орви", "log_ws_грипп"]}

all_metrics = []
test_predictions = {}


def make_scaled_exog(exog_raw, ws_cols, fit_end):
    ex = exog_raw.copy()
    if ws_cols:
        sc = StandardScaler().fit(ex.loc[dates <= fit_end, ws_cols])
        ex[ws_cols] = sc.transform(ex[ws_cols])
    return ex


for h in HORIZONS:
    best_no_cfg, best_no_mae = None, float("inf")
    best_ws_cfg, best_ws_mae = None, float("inf")

    for use_harm2 in [False, True]:
        seas_cols = ["week_sin", "week_cos"] + (["week_sin2", "week_cos2"] if use_harm2 else [])
        ex_seas = df[seas_cols].copy()
        for cand_order, cand_trend in CAND_ORDERS:
            try:
                mae_no = cv_arimax_mae(y, ex_seas, [], dates, h, cand_order, cand_trend)
                if mae_no < best_no_mae:
                    best_no_mae = mae_no
                    best_no_cfg = (cand_order, cand_trend, use_harm2, ex_seas, [])
            except Exception:
                pass

            for ws_name, ws_cols in WS_MODES.items():
                ws_shifted = df[ws_cols].shift(h).bfill()
                ex_ws = pd.concat([ex_seas, ws_shifted], axis=1)
                try:
                    mae_ws = cv_arimax_mae(y, ex_ws, ws_cols, dates, h, cand_order, cand_trend)
                    if mae_ws < best_ws_mae:
                        best_ws_mae = mae_ws
                        best_ws_cfg = (cand_order, cand_trend, use_harm2, ws_name, ex_ws, ws_cols)
                except Exception:
                    pass

    no_ord, no_tr, no_h2, no_ex_raw, _ = best_no_cfg
    ws_ord, ws_tr, ws_h2, ws_nm, ws_ex_raw, ws_cols = best_ws_cfg
    print(f"h={h} | без WS: {no_ord} tr={no_tr} harm2={no_h2} | с WS: {ws_ord} tr={ws_tr} harm2={ws_h2} ws={ws_nm}")

    res_no_tr = walk_forward_arimax(y, make_scaled_exog(no_ex_raw, [], TRAIN_END), dates, h, no_ord, no_tr, fit_end_date=TRAIN_END)
    res_no_full = walk_forward_arimax(y, make_scaled_exog(no_ex_raw, [], VAL_END), dates, h, no_ord, no_tr, fit_end_date=VAL_END)
    res_ws_tr = walk_forward_arimax(y, make_scaled_exog(ws_ex_raw, ws_cols, TRAIN_END), dates, h, ws_ord, ws_tr, fit_end_date=TRAIN_END)
    res_ws_full = walk_forward_arimax(y, make_scaled_exog(ws_ex_raw, ws_cols, VAL_END), dates, h, ws_ord, ws_tr, fit_end_date=VAL_END)

    for model_name, r_tr, r_full in [
        ("ARIMAX (без Wordstat)", res_no_tr, res_no_full),
        ("ARIMAX (с Wordstat)", res_ws_tr, res_ws_full),
    ]:
        for split_name, src in [("Train", r_tr), ("Validation", r_tr), ("Test", r_full)]:
            part = src[src["split"] == split_name]
            m = calc_metrics(part["fact"], part["pred"])
            all_metrics.append({
                "Модель": model_name,
                "Горизонт_нед": h,
                "Выборка": split_name,
                **m,
            })

    t_no = res_no_full[res_no_full["split"] == "Test"].reset_index(drop=True)
    t_ws = res_ws_full[res_ws_full["split"] == "Test"].reset_index(drop=True)
    test_predictions[h] = pd.DataFrame({
        "target_date": pd.to_datetime(t_ws["target_date"]),
        "fact": t_ws["fact"].values,
        "arimax_no_ws": t_no["pred"].values,
        "arimax_with_ws": t_ws["pred"].values,
    })

metrics_df = pd.DataFrame(all_metrics)
metrics_path = REPORTS_DIR / "metrics_model_4_sarimax.csv"
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

print("=== 1. Сравнение на отложенной тестовой выборке (Test): ARIMAX vs Baseline AR vs Gradient Boosting ===")
test_m4 = metrics_df[metrics_df["Выборка"] == "Test"].copy()
frames = [test_m4]

if BASELINE_METRICS_PATH.exists():
    b_df = pd.read_csv(BASELINE_METRICS_PATH)
    b_ar = b_df[(b_df["Выборка"] == "Test") & (b_df["Модель"] == "Baseline AR (без Wordstat)")]
    frames.append(b_ar[test_m4.columns])

if M3_METRICS_PATH.exists():
    m3_df = pd.read_csv(M3_METRICS_PATH)
    gb = m3_df[(m3_df["Выборка"] == "Test") & (m3_df["Модель"] == "Gradient Boosting (с Wordstat)")]
    frames.append(gb[test_m4.columns])

comp = pd.concat(frames, ignore_index=True).sort_values(["Горизонт_нед", "MAE"])
print(comp.to_string(index=False))

print("\n=== 2. Проверка устойчивости ARIMAX (с Wordstat) на Train / Validation / Test ===")
print(metrics_df[metrics_df["Модель"] == "ARIMAX (с Wordstat)"].to_string(index=False))

# --- Отдельные графики (строго 1 график на файл) ---
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

saved_figs = []
for h in [1, 2]:
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    p_df = test_predictions[h]
    m_no = test_m4[(test_m4["Модель"] == "ARIMAX (без Wordstat)") & (test_m4["Горизонт_нед"] == h)].iloc[0]
    m_ws = test_m4[(test_m4["Модель"] == "ARIMAX (с Wordstat)") & (test_m4["Горизонт_нед"] == h)].iloc[0]

    ax.plot(p_df["target_date"], p_df["fact"], color="#0f2c59", linewidth=2.3, marker="o", markersize=4.5, label="Факт (Роспотребнадзор)")
    ax.plot(p_df["target_date"], p_df["arimax_no_ws"], color="#94a3b8", linestyle="--", linewidth=1.7, label=f"ARIMAX без Wordstat (MAE={m_no['MAE']}, MAPE={m_no['MAPE_%']}%)")
    ax.plot(p_df["target_date"], p_df["arimax_with_ws"], color="#0f766e", linewidth=2.1, label=f"ARIMAX + Wordstat (MAE={m_ws['MAE']}, MAPE={m_ws['MAPE_%']}%)")

    ax.set_title(f"Test: прогноз заболеваемости на {h} нед. вперёд (классическая модель ARIMAX)", fontsize=11.5)
    ax.set_ylabel("Заболеваемость на 10 тыс. населения", fontsize=10)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.8, loc="upper left")

    fig.tight_layout()
    out_path = FIG_DIR / f"model_4_forecast_h{h}.png"
    fig.savefig(out_path)
    plt.close(fig)
    saved_figs.append(out_path)

# Отдельный график зависимости MAE от горизонта прогноза (h = 1..4)
fig, ax = plt.subplots(figsize=(8.8, 4.5), dpi=150)
for model_label, color, marker, ls in [
    ("ARIMAX (без Wordstat)", "#94a3b8", "s", "--"),
    ("ARIMAX (с Wordstat)", "#0f766e", "o", "-"),
]:
    sub = test_m4[test_m4["Модель"] == model_label].sort_values("Горизонт_нед")
    ax.plot(sub["Горизонт_нед"], sub["MAE"], color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6, label=model_label)

if M3_METRICS_PATH.exists():
    m3_df = pd.read_csv(M3_METRICS_PATH)
    gb_sub = m3_df[(m3_df["Выборка"] == "Test") & (m3_df["Модель"] == "Gradient Boosting (с Wordstat)")].sort_values("Горизонт_нед")
    ax.plot(gb_sub["Горизонт_нед"], gb_sub["MAE"], color="#7c3aed", marker="^", linestyle="-.", linewidth=2.0, markersize=6, label="Gradient Boosting (с Wordstat)")

ax.set_title("Test: изменение средней ошибки MAE при увеличении горизонта прогноза (1–4 недели)", fontsize=11)
ax.set_xlabel("Горизонт прогнозирования h (недель)", fontsize=10)
ax.set_ylabel("MAE (случаев на 10 тыс. населения)", fontsize=10)
ax.set_xticks(HORIZONS)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(fontsize=9.0, loc="upper left")

fig.tight_layout()
horiz_path = FIG_DIR / "model_4_horizon_mae.png"
fig.savefig(horiz_path)
plt.close(fig)
saved_figs.append(horiz_path)

print("\nСохранены отдельные артефакты:")
print(f"  - {metrics_path}")
for fp in saved_figs:
    print(f"  - {fp}")