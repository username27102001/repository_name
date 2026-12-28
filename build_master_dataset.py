# -*- coding: utf-8 -*-
"""
Объединение данных Роспотребнадзора и Яндекс Wordstat в единую витрину
(data/processed/master_dataset.csv) с интерполяцией 2 пропущенных недель
и генерацией временных признаков без утечки из будущего.
"""

import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

FLU_CLEAN = PROC_DIR / "flu_ulyanovsk_clean.csv"
WS_RAW = RAW_DIR / "yandex_wordstat_ulyanovsk.csv"
CATALOG_FILE = RAW_DIR / "sources_catalog.csv"

MASTER_CSV = PROC_DIR / "master_dataset.csv"
MASTER_XLSX = PROC_DIR / "master_dataset.xlsx"

QUERY_COL_MAP = {
    "грипп": "ws_грипп",
    "ОРВИ": "ws_орви",
    "температура": "ws_температура",
    "кашель": "ws_кашель",
    "насморк": "ws_насморк",
    "боль в горле": "ws_боль_в_горле",
}


def clean_sources_catalog():
    """Оставляет в справочнике источников только Роспотребнадзор и Яндекс Wordstat."""
    if not CATALOG_FILE.exists():
        return
    cat = pd.read_csv(CATALOG_FILE)
    cat = cat[~cat["Источник"].str.contains("Google Trends", case=False, na=False)].copy()
    cat.to_csv(CATALOG_FILE, index=False, encoding="utf-8-sig")
    print(f"Справочник источников обновлен ({CATALOG_FILE}): оставлено {len(cat)} источника.")


def main():
    clean_sources_catalog()

    df_flu = pd.read_csv(FLU_CLEAN)
    df_ws = pd.read_csv(WS_RAW)

    # 1. Разворачиваем Яндекс Wordstat из длинного формата в широкий (1 строка = 1 неделя)
    ws_wide = (
        df_ws.pivot(index="дата", columns="запрос", values="частота")
        .rename(columns=QUERY_COL_MAP)
        .reset_index()
        .rename(columns={"дата": "дата_начала"})
    )
    ws_cols = [c for c in QUERY_COL_MAP.values() if c in ws_wide.columns]
    ws_wide["ws_сумма"] = ws_wide[ws_cols].sum(axis=1)

    # 2. Строим полную непрерывную сетку понедельников (2024-02-19 .. 2026-11-30)
    all_mondays = pd.date_range(
        start=ws_wide["дата_начала"].min(),
        end=ws_wide["дата_начала"].max(),
        freq="W-MON",
    )
    calendar_df = pd.DataFrame({"дата_начала": all_mondays.strftime("%Y-%m-%d")})
    calendar_df["дата_конца"] = (all_mondays + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    iso_cal = all_mondays.isocalendar()
    calendar_df["год_недели"] = iso_cal.year.values
    calendar_df["iso_неделя"] = iso_cal.week.values
    calendar_df["регион"] = "Ульяновская область"
    calendar_df["болезнь"] = "ОРВИ и грипп"

    # 3. Объединяем календарь, Роспотребнадзор и Яндекс Wordstat
    flu_cols = [
        "дата_начала",
        "случаев_область",
        "показатель_область",
        "случаев_ульяновск",
        "показатель_ульяновск",
    ]
    df = calendar_df.merge(df_flu[flu_cols], on="дата_начала", how="left")
    df = df.merge(ws_wide, on="дата_начала", how="left")

    '''# 4. Фиксируем пропущенные недели и выполняем линейную интерполяцию
    df["is_imputed"] = (
        df["показатель_область"].isna() | df["показатель_ульяновск"].isna()
    ).astype(int)

    imputed_dates = df.loc[df["is_imputed"] == 1, "дата_начала"].tolist()
    print(f"Недели с интерполяцией показателей ({len(imputed_dates)} шт.): {imputed_dates}")

    for col in ["показатель_область", "показатель_ульяновск"]:
        df[col] = df[col].interpolate(method="linear").round(2)'''

    '''# 4. Фиксируем пропущенные недели и выбросы городского показателя, выполняем интерполяцию
    city_ratio = df["показатель_ульяновск"] / df["показатель_область"]
    city_outliers_mask = city_ratio < 1.05

    if city_outliers_mask.any():
        outlier_dates = df.loc[city_outliers_mask, "дата_начала"].tolist()
        print(f"Выявлены выбросы показателя по г. Ульяновску (отношение < 1.05): {outlier_dates}")
        df.loc[city_outliers_mask, "показатель_ульяновск"] = np.nan

    df["is_imputed"] = (
            df["показатель_область"].isna() | df["показатель_ульяновск"].isna()
    ).astype(int)

    imputed_dates = df.loc[df["is_imputed"] == 1, "дата_начала"].tolist()
    print(f"Недели с интерполяцией показателей ({len(imputed_dates)} шт.): {imputed_dates}")

    for col in ["показатель_область", "показатель_ульяновск"]:
        df[col] = df[col].interpolate(method="linear").round(2)'''

    # 4. Фиксируем пропущенные недели и выбросы городского показателя
    city_ratio = df["показатель_ульяновск"] / df["показатель_область"]
    city_outliers_mask = city_ratio < 1.05

    if city_outliers_mask.any():
        outlier_dates = df.loc[city_outliers_mask, "дата_начала"].tolist()
        print(f"Выявлены выбросы показателя по г. Ульяновску (отношение < 1.05): {outlier_dates}")
        df.loc[city_outliers_mask, "показатель_ульяновск"] = np.nan

    df["is_imputed"] = (
            df["показатель_область"].isna() | df["показатель_ульяновск"].isna()
    ).astype(int)

    imputed_dates = df.loc[df["is_imputed"] == 1, "дата_начала"].tolist()
    print(f"Недели с интерполяцией показателей ({len(imputed_dates)} шт.): {imputed_dates}")

    # Шаг 4.1: Для 2 полностью пропущенных недель восстанавливаем областной показатель по времени
    df["показатель_область"] = df["показатель_область"].interpolate(method="linear").round(2)

    # Шаг 4.2: Оцениваем линейную зависимость город -> область по чистым неделям
    # и восстанавливаем пропуски/выбросы города по фактическому показателю области этой же недели
    clean_pairs = df.dropna(subset=["показатель_область", "показатель_ульяновск"])
    slope, intercept = np.polyfit(
        clean_pairs["показатель_область"],
        clean_pairs["показатель_ульяновск"],
        deg=1,
    )

    missing_city = df["показатель_ульяновск"].isna()
    df.loc[missing_city, "показатель_ульяновск"] = (
            slope * df.loc[missing_city, "показатель_область"] + intercept
    ).round(2)

    # 5. Генерация признаков (строго по прошлым/текущим значениям, без утечки из будущего)
    # Сезонность (номер недели в году на единичной окружности)
    df["week_sin"] = np.sin(2 * np.pi * df["iso_неделя"] / 52.0).round(4)
    df["week_cos"] = np.cos(2 * np.pi * df["iso_неделя"] / 52.0).round(4)

    # Лаги целевого показателя (1..4 недели назад)
    for lag in (1, 2, 3, 4):
        df[f"target_lag_{lag}"] = df["показатель_область"].shift(lag)

    # Скользящие средние и темп прироста целевого показателя по уже известным неделям
    df["target_roll_mean_2"] = df["показатель_область"].shift(1).rolling(2).mean().round(2)
    df["target_roll_mean_4"] = df["показатель_область"].shift(1).rolling(4).mean().round(2)
    df["target_diff_1"] = (df["target_lag_1"] - df["target_lag_2"]).round(2)

    # Лаги поисковых запросов Вордстата (текущая неделя t и 1..3 недели назад)
    for col in ws_cols + ["ws_сумма"]:
        for lag in (1, 2, 3):
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    # 6. Сохранение итоговой витрины
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(MASTER_CSV, index=False, encoding="utf-8-sig")
    df.to_excel(MASTER_XLSX, index=False)

    print(f"\nСохранено {len(df)} недель и {df.shape[1]} столбцов в:")
    print(f"  - {MASTER_CSV}")
    print(f"  - {MASTER_XLSX}")
    print("\nПроверка пропусков в базовых полях:")
    base_check = [
        "дата_начала",
        "показатель_область",
        "показатель_ульяновск",
        "ws_сумма",
    ]
    print(df[base_check].isna().sum().to_string())


if __name__ == "__main__":
    main()