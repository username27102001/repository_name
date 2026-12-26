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
from sklearn.preprocessing import RobustScaler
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
WS_EXOG_COLS = ["ws_орви", "log_ws_грипп"]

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
    order: tuple[int, int, int] = (2, 0, 1),
) -> pd.DataFrame:
    """
    Обучает ARIMAX на обучающем окне и выполняет последовательный walk-forward прогноз
    на горизонт h недель с обновлением состояния через res.apply() без повторной подгонки весов.
    """
    train_mask = (dates >= TRAIN_START) & (dates <= TRAIN_END)
    train_end_idx = int(np.where(train_mask)[0][-1])

    # Обучаем модель строго на данных до конца Train
    base_model = SARIMAX(
        y.iloc[: train_end_idx + 1],
        exog=exog.iloc[: train_end_idx + 1],
        order=order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted_res = base_model.fit(disp=False)

    records = []

    # Прогноз внутри Train (in-sample fitted values)
    in_sample = fitted_res.fittedvalues
    for idx in range(len(y)):
        d = dates.iloc[idx]
        if TRAIN_START <= d <= TRAIN_END:
            records.append({
                "target_date": d,
                "split": "Train",
                "fact": float(y.iloc[idx]),
                "pred": float(in_sample.iloc[idx]),
            })

    # Walk-forward прогноз для Validation и Test:
    # для целевой недели tau = origin + h используем данные строго до origin = tau - h
    for tau in range(train_end_idx + 1, len(y)):
        d = dates.iloc[tau]
        if d > TEST_END:
            break
        origin = tau - h
        if origin < 0:
            continue

        updated_res = fitted_res.apply(
            y.iloc[: origin + 1],
            exog=exog.iloc[: origin + 1],
        )
        # Для h=1 совпадает с exog.iloc[origin+1:tau+1]; для h>=2 удерживает последний известный вектор Wordstat от origin
        future_exog = exog.iloc[origin + 1: tau + 1].copy()
        if h > 1 and future_exog.shape[1] > 2:
            future_exog.iloc[:, 2:] = future_exog.iloc[[0], 2:].values

        fc = updated_res.forecast(
            steps=h,
            exog=future_exog,
        )
        pred_val = float(fc.iloc[-1])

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
            "pred": pred_val,
        })

    return pd.DataFrame(records)

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).sort_values("дата_начала").reset_index(drop=True)
    df["log_ws_грипп"] = np.log1p(df["ws_грипп"])
    dates = df["дата_начала"]
    y = df["показатель_область"].astype(float)

    train_mask = (dates >= TRAIN_START) & (dates <= TRAIN_END)

    all_metrics = []
    test_predictions = {}

    for h in HORIZONS:
        # 1. Экзогенные признаки только с годовой сезонностью (без Wordstat)
        exog_season = df[["week_sin", "week_cos"]].copy()

        # 2. Экзогенные признаки с добавлением запросов Wordstat (сдвиг на 1 нед. сохраняет полную идентичность для h=1
        # и передаёт актуальный срез origin на все шаги для h>=2)
        ws_shifted = df[WS_EXOG_COLS].shift(1).bfill()
        scaler = RobustScaler()
        scaler.fit(ws_shifted.loc[train_mask])
        ws_scaled = pd.DataFrame(
            scaler.transform(ws_shifted),
            columns=[f"{c}_scaled" for c in WS_EXOG_COLS],
            index=df.index,
        )
        exog_with_ws = pd.concat([exog_season, ws_scaled], axis=1)

        # Отбор между стационарными ARIMAX(2,0,0) и ARIMAX(1,0,1) строго по Validation MAE
        best_no_ws, best_val_no = None, float("inf")
        best_with_ws, best_val_ws = None, float("inf")
        for cand_order in [(2, 0, 0), (1, 0, 1)]:
            cand_no = walk_forward_arimax(y, exog_season, dates, h=h, order=cand_order)
            v_no = cand_no[cand_no["split"] == "Validation"]
            mae_no = mean_absolute_error(v_no["fact"], v_no["pred"])
            if mae_no < best_val_no:
                best_val_no = mae_no
                best_no_ws = cand_no

            cand_ws = walk_forward_arimax(y, exog_with_ws, dates, h=h, order=cand_order)
            v_ws = cand_ws[cand_ws["split"] == "Validation"]
            mae_ws = mean_absolute_error(v_ws["fact"], v_ws["pred"])
            if mae_ws < best_val_ws:
                best_val_ws = mae_ws
                best_with_ws = cand_ws

        res_no_ws = best_no_ws
        res_with_ws = best_with_ws

        for model_name, res_df in [
            ("ARIMAX (без Wordstat)", res_no_ws),
            ("ARIMAX (с Wordstat)", res_with_ws),
        ]:
            for split_name in ["Train", "Validation", "Test"]:
                part = res_df[res_df["split"] == split_name]
                m = calc_metrics(part["fact"], part["pred"])
                all_metrics.append({
                    "Модель": model_name,
                    "Горизонт_нед": h,
                    "Выборка": split_name,
                    **m,
                })

        t_no = res_no_ws[res_no_ws["split"] == "Test"].reset_index(drop=True)
        t_ws = res_with_ws[res_with_ws["split"] == "Test"].reset_index(drop=True)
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

if __name__ == "__main__":
    main()