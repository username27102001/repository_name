# -*- coding: utf-8 -*-
"""
Сбор и нормализация недельной поисковой активности из Яндекс Wordstat
по Ульяновской области (регион 195) за период 2024-02-19 .. 2026-12-06.
"""

import os
import re
import time
import datetime as dt
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path("data/raw")
WS_OUT = RAW_DIR / "yandex_wordstat_ulyanovsk.csv"
WS_MANUAL_DIR = RAW_DIR / "wordstat_manual"
CATALOG_FILE = RAW_DIR / "sources_catalog.csv"

REGION_NAME = "Ульяновская область"
WS_REGION_ID = 195
DATE_FROM = "2024-02-19"
DATE_TO = "2026-12-06"

QUERIES = [
    "грипп",
    "ОРВИ",
    "температура",
    "кашель",
    "насморк",
    "боль в горле",
]

YANDEX_WORDSTAT_TOKEN = os.getenv("YANDEX_WORDSTAT_TOKEN", "").strip()
WS_API_URL = "https://api.wordstat.yandex.net/v1/dynamics"
WS_PAUSE = 1.0

MONTHS_RU = {
    "января": 1, "январь": 1,
    "февраля": 2, "февраль": 2,
    "марта": 3, "март": 3,
    "апреля": 4, "апрель": 4,
    "мая": 5, "май": 5,
    "июня": 6, "июнь": 6,
    "июля": 7, "июль": 7,
    "августа": 8, "август": 8,
    "сентября": 9, "сентябрь": 9,
    "октября": 10, "октябрь": 10,
    "ноября": 11, "ноябрь": 11,
    "декабря": 12, "декабрь": 12,
}

RE_DATE_RU = re.compile(r"(\d{1,2})\s+([а-яё]+)\s+(\d{4})", re.IGNORECASE)
RE_DATE_NUM = re.compile(r"(\d{2}\.\d{2}\.\d{4}|\d{4}-\d{2}-\d{2})")


def to_monday_iso(d: dt.date) -> str:
    """Приводит дату к понедельнику отчетной недели в формате YYYY-MM-DD."""
    return (d - dt.timedelta(days=d.weekday())).isoformat()


def extract_period_monday(raw_date: str) -> str | None:
    """Извлекает дату начала периода ('19 февраля 2024 – 25 февраля 2024' или числовую) и выравнивает на понедельник."""
    m_ru = RE_DATE_RU.search(raw_date)
    if m_ru:
        day = int(m_ru.group(1))
        month_num = MONTHS_RU.get(m_ru.group(2).lower())
        year = int(m_ru.group(3))
        if month_num:
            try:
                return to_monday_iso(dt.date(year, month_num, day))
            except ValueError:
                return None

    m_num = RE_DATE_NUM.search(raw_date)
    if m_num:
        try:
            d = pd.to_datetime(m_num.group(1), dayfirst=True).date()
            return to_monday_iso(d)
        except ValueError:
            return None

    return None


def read_wordstat_file(path: Path) -> pd.DataFrame:
    """Читает CSV или XLSX из интерфейса Wordstat с учетом кодировки и разделителя."""
    if path.suffix.lower() == ".xlsx":
        raw_df = pd.read_excel(path, header=None)
    else:
        raw_df = None
        for enc in ("utf-8-sig", "utf-8", "cp1251"):
            try:
                text = path.read_text(encoding=enc)
                first_line = next((line for line in text.splitlines() if line.strip()), "")
                sep = ";" if ";" in first_line else ("," if "," in first_line else "\t")
                raw_df = pd.read_csv(path, sep=sep, header=None, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if raw_df is None:
            raise ValueError(f"Не удалось определить кодировку файла {path.name}")

    header_row = 0
    for i, row in raw_df.iterrows():
        joined = " ".join(str(x) for x in row.values if pd.notna(x))
        if re.search(r"период|дата", joined, re.IGNORECASE):
            header_row = i
            break

    df = raw_df.iloc[header_row + 1 :].copy()
    df.columns = [str(c).strip() for c in raw_df.iloc[header_row].values]
    return df.reset_index(drop=True)


def parse_manual_wordstat(unload_date: str) -> list[dict]:
    """Разбирает все файлы из data/raw/wordstat_manual/."""
    if not WS_MANUAL_DIR.exists():
        return []

    rows = []
    files = list(WS_MANUAL_DIR.glob("*.csv")) + list(WS_MANUAL_DIR.glob("*.xlsx"))
    for path in sorted(files):
        q_name = path.stem.strip()
        df_m = read_wordstat_file(path)
        if df_m.shape[1] < 2:
            print(f"  ! Пропуск {path.name}: меньше 2 столбцов")
            continue

        date_col = df_m.columns[0]
        count_col = next(
            (c for c in df_m.columns[1:] if re.search(r"запрос|показ|count|число|абсолют", str(c), re.I)),
            df_m.columns[1],
        )

        parsed_count = 0
        for _, r in df_m.iterrows():
            monday_iso = extract_period_monday(str(r[date_col]).strip())
            if not monday_iso:
                continue

            raw_val = re.sub(r"[\s\u00a0]", "", str(r[count_col])).replace(",", ".")
            num_val = pd.to_numeric(raw_val, errors="coerce")
            if pd.isna(num_val):
                continue

            rows.append(
                {
                    "регион": REGION_NAME,
                    "дата": monday_iso,
                    "запрос": q_name,
                    "частота": int(round(float(num_val))),
                    "источник": "Яндекс Wordstat",
                    "дата выгрузки": unload_date,
                }
            )
            parsed_count += 1
        print(f"  Файл {path.name} -> запрос «{q_name}»: считано {parsed_count} недель")
    return rows


def fetch_api_wordstat(unload_date: str) -> list[dict]:
    """Выгружает динамику через официальный API Яндекс Wordstat."""
    headers = {
        "Authorization": f"Bearer {YANDEX_WORDSTAT_TOKEN}",
        "Content-Type": "application/json; charset=utf-8",
    }
    rows = []
    for q in QUERIES:
        print(f"  [Wordstat API] Запрос: «{q}»...")
        payload = {
            "phrase": q,
            "regions": [WS_REGION_ID],
            "period": "weekly",
            "fromDate": DATE_FROM,
            "toDate": DATE_TO,
        }
        try:
            resp = requests.post(WS_API_URL, json=payload, headers=headers, timeout=30)
            if resp.status_code != 200:
                print(f"    ! HTTP {resp.status_code}: {resp.text[:200]}")
                continue
            for item in resp.json().get("dynamics", []):
                monday_iso = extract_period_monday(str(item["date"]))
                if monday_iso:
                    rows.append(
                        {
                            "регион": REGION_NAME,
                            "дата": monday_iso,
                            "запрос": q,
                            "частота": int(item["count"]),
                            "источник": "Яндекс Wordstat",
                            "дата выгрузки": unload_date,
                        }
                    )
        except Exception as e:
            print(f"    ! Ошибка запроса «{q}»: {e}")
        time.sleep(WS_PAUSE)
    return rows


def update_catalog(df: pd.DataFrame):
    """Обновляет справочник источников sources_catalog.csv."""
    period_str = f"{df['дата'].min()} — {df['дата'].max()}"
    unload_date = dt.date.today().isoformat()
    new_row = pd.DataFrame(
        [
            {
                "Источник": "Яндекс Wordstat",
                "Показатель": "Абсолютная частота запросов в неделю",
                "Регионы": REGION_NAME,
                "Период": period_str,
                "Дата выгрузки": unload_date,
                "Файл": WS_OUT.as_posix(),
            }
        ]
    )
    if CATALOG_FILE.exists():
        cat = pd.read_csv(CATALOG_FILE)
        cat = cat[cat["Источник"] != "Яндекс Wordstat"]
        cat = pd.concat([cat, new_row], ignore_index=True)
    else:
        cat = new_row
    cat.to_csv(CATALOG_FILE, index=False, encoding="utf-8-sig")


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    WS_MANUAL_DIR.mkdir(parents=True, exist_ok=True)
    unload_date = dt.date.today().isoformat()

    if YANDEX_WORDSTAT_TOKEN:
        print("=== Сбор Яндекс Wordstat через API ===")
        rows = fetch_api_wordstat(unload_date)
    else:
        print(f"=== Разбор ручных выгрузок из {WS_MANUAL_DIR} ===")
        rows = parse_manual_wordstat(unload_date)

    if not rows:
        print(
            "\nФайлы не найдены или пусты.\n"
            f"Сохраните CSV/XLSX из раздела «Динамика -> По неделям» в {WS_MANUAL_DIR}\\ "
            "и запустите скрипт повторно."
        )
        return

    cols = ["регион", "дата", "запрос", "частота", "источник", "дата выгрузки"]
    df = pd.DataFrame(rows)
    df = df[(df["дата"] >= DATE_FROM) & (df["дата"] <= DATE_TO)].copy()
    df = (
        df[cols]
        .sort_values(["запрос", "дата"])
        .drop_duplicates(subset=["регион", "дата", "запрос"], keep="last")
        .reset_index(drop=True)
    )

    df.to_csv(WS_OUT, index=False, encoding="utf-8-sig")
    update_catalog(df)

    print(f"\nСохранено {len(df)} строк в {WS_OUT}")
    print("\n--- Проверка Яндекс Wordstat ---")
    for q, grp in df.groupby("запрос"):
        print(
            f"  «{q}»: {len(grp)} недель "
            f"({grp['дата'].min()} .. {grp['дата'].max()}), "
            f"нулевых значений: {(grp['частота'] == 0).sum()}"
        )


if __name__ == "__main__":
    main()