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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

DATA_PATH = Path("data/processed/master_dataset.csv")
REPORTS_DIR = Path("reports")
FINAL_DIR = REPORTS_DIR / "final"
BASELINE_METRICS_PATH = FINAL_DIR / "metrics_model_1_baseline_final.csv"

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

print("Модель 2 (v7): подбор raw/log, 1/2 гармоники, ws_орви_diff_1, ws_орви_surge по TimeSeriesSplit")

baseline_df = pd.read_csv(BASELINE_METRICS_PATH) if BASELINE_METRICS_PATH.exists() else pd.DataFrame()

all_metrics = []
all_preds = []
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
            preds = pipe.predict(part[f_cols])
            m = calc_metrics(part["target_y"], preds)
            all_metrics.append({
                "Модель": model_name,
                "Горизонт_нед": h,
                "Выборка": split_name,
                "Best_alpha": alpha,
                **m,
            })
            all_preds.append(make_preds_df(part, preds, model_name, h, split_name))

    if h == 1:
        r_map = dict(zip(r_cols, r_full.named_steps["model"].coef_))
        e_map = dict(zip(e_cols, e_full.named_steps["model"].coef_))
        coefs_h1 = pd.DataFrame({
            "feature": r_cols,
            "ridge_coef": [r_map[c] for c in r_cols],
            "elastic_coef": [e_map.get(c, 0.0) for c in r_cols],
        })

metrics_df = pd.DataFrame(all_metrics)
metrics_path = FINAL_DIR / "metrics_model_2_ridge_elasticnet_final.csv"
metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

preds_df = pd.concat(all_preds, ignore_index=True)
preds_path = FINAL_DIR / "preds_model_2_ridge_elasticnet_final.csv"
preds_df.to_csv(preds_path, index=False, encoding="utf-8-sig")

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

print("\nСохранены артефакты:")
print(f"  - {metrics_path}")
print(f"  - {preds_path} ({len(preds_df)} строк)")