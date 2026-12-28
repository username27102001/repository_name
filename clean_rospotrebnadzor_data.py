# -*- coding: utf-8 -*-
"""
Доочистка сырой выгрузки Роспотребнадзора (data/raw/flu_ulyanovsk.csv)
и формирование чистого датасета data/processed/flu_ulyanovsk_clean.csv.
"""

import re
import time
import datetime as dt
from pathlib import Path

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

RAW_CSV = Path("data/raw/flu_ulyanovsk.csv")
PROC_DIR = Path("data/processed")
CLEAN_CSV = PROC_DIR / "flu_ulyanovsk_clean.csv"
CLEAN_XLSX = PROC_DIR / "flu_ulyanovsk_clean.xlsx"
CATALOG_FILE = Path("data/raw/sources_catalog.csv")

YEARS = {2024, 2025, 2026}
PAUSE = 1.0

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
}

session = requests.Session()
session.verify = False
session.headers.update(HEADERS)

RE_ANY_PERIOD = re.compile(
    r"(?:с\s+)?(\d{2}\.\d{2}\.\d{4})\s*г?\.?\s*(?:по|[-–—])\s*(\d{2}\.\d{2}\.\d{4})",
    re.IGNORECASE,
)
RE_SINGLE_DATE = re.compile(r"на\s+(\d{2}\.\d{2}\.\d{4})", re.IGNORECASE)
RE_WEEK_NO = re.compile(r"(\d{1,2})\s*[-–—]?\s*(?:ю|я|е|й)?\s*недел", re.IGNORECASE)
RE_CITY_START = re.compile(r"(?:В|По)\s+г\.?\s*Ульяновск[еу]\b", re.IGNORECASE)

RE_CASES = re.compile(
    r"(?:зарегистрировано|заболело)\s+([\d\s\u00a0]+)\s+(?:случа(?:ев|я|й)|чел)",
    re.IGNORECASE,
)
# Исключаем проценты (?!\s*%), чтобы не захватывать отклонения от эпидпорога
RE_RATE = re.compile(
    r"(?:интенсивный\s+показатель(?:\s+на\s+\d+\s*тыс\.?\s*(?:населения)?)?\s*[-–—:]?\s*"
    r"|показатель\s+заболеваемости[^.!?]*?составил\s*)"
    r"(\d+(?:[.,]\d+)?)(?!\s*%)",
    re.IGNORECASE,
)


def norm_num(x: str) -> str:
    return (x or "").replace(" ", "").replace("\u00a0", "").replace(",", ".")


def to_int(s):
    s = norm_num(s)
    return int(s) if s and s.isdigit() else None


def to_float(s):
    try:
        return float(norm_num(s))
    except (TypeError, ValueError):
        return None


def fetch(url: str) -> str | None:
    for attempt in range(1, 4):
        try:
            r = session.get(url, timeout=30)
            if r.status_code == 200 and len(r.content) > 1500:
                return r.text
            time.sleep(2 * attempt)
        except requests.RequestException:
            time.sleep(2 * attempt)
    return None


def parse_clean_article(html: str) -> dict:
    soup = BeautifulSoup(html, "lxml")
    body = re.sub(r"\s+", " ", soup.get_text(" ")).strip()

    # 1. Даты периода
    date_from = date_to = None
    m_per = RE_ANY_PERIOD.search(body)
    if m_per:
        try:
            date_from = dt.datetime.strptime(m_per.group(1), "%d.%m.%Y").date()
            date_to = dt.datetime.strptime(m_per.group(2), "%d.%m.%Y").date()
        except ValueError:
            pass
    else:
        m_single = RE_SINGLE_DATE.search(body)
        if m_single:
            try:
                date_to = dt.datetime.strptime(m_single.group(1), "%d.%m.%Y").date()
                date_from = date_to - dt.timedelta(days=6)
            except ValueError:
                pass

    m_w = RE_WEEK_NO.search(body)
    week_no = int(m_w.group(1)) if m_w else None

    # Исправление опечатки Роспотребнадзора в дате начала (как 16.05.2025 - 22.06.2025)
    if date_from and date_to and (date_to - date_from).days > 10:
        date_from = date_to - dt.timedelta(days=6)

    year = date_to.year if date_to else (date_from.year if date_from else None)

    # 2. Выделяем именно предложение/абзац про ОРВИ и грипп
    m_city = RE_CITY_START.search(body)
    before_city = body[: m_city.start()] if m_city else body
    city_part = body[m_city.start() : m_city.start() + 350] if m_city else ""

    # Ищем в тексте до г. Ульяновска фрагмент с упоминанием ОРВИ/гриппа
    reg_matches = list(re.finditer(r"ОРВИ(?:\s+и\s+грипп\w*)?", before_city, re.IGNORECASE))
    if reg_matches:
        pos = reg_matches[-1].start()
        region_part = before_city[max(0, pos - 180) : pos + 250]
    else:
        region_part = before_city[-400:]

    reg_cases = to_int(m.group(1)) if (m := RE_CASES.search(region_part)) else None
    reg_rate = to_float(m.group(1)) if (m := RE_RATE.search(region_part)) else None

    city_cases = to_int(m.group(1)) if (m := RE_CASES.search(city_part)) else None
    city_rate = to_float(m.group(1)) if (m := RE_RATE.search(city_part)) else None

    return {
        "год_недели": year,
        "неделя_по_тексту": week_no,
        "iso_неделя": date_from.isocalendar()[1] if date_from else None,
        "дата_начала": date_from.isoformat() if date_from else None,
        "дата_конца": date_to.isoformat() if date_to else None,
        "случаев_область": reg_cases,
        "показатель_область": reg_rate,
        "случаев_ульяновск": city_cases,
        "показатель_ульяновск": city_rate,
    }


def main():
    df = pd.read_csv(RAW_CSV)
    print(f"Загружено из {RAW_CSV}: {len(df)} строк")

    # Выбираем все проблемные строки из аудита
    mask_problem = (
        df["дата_начала"].isna()
        | df["год_недели"].isna()
        | (
            df["случаев_область"].notna()
            & df["случаев_ульяновск"].notna()
            & (df["случаев_ульяновск"] > df["случаев_область"])
        )
        | (
            df["неделя_по_тексту"].notna()
            & df["iso_неделя"].notna()
            & (df["неделя_по_тексту"] != df["iso_неделя"])
        )
        | df["случаев_область"].isna()
        | df["случаев_ульяновск"].isna()
        | (df["показатель_ульяновск"] < 15)
    )

    problem_idx = df[mask_problem].index.tolist()
    print(f"Перепроверяем проблемных ссылок: {len(problem_idx)}")

    for idx in problem_idx:
        url = df.loc[idx, "ссылка"]
        html = fetch(url)
        if not html:
            print(f"  ! Не удалось загрузить {url}")
            continue

        fixed = parse_clean_article(html)
        print(
            f"  [{idx}] {url.split('/')[-2]} -> "
            f"даты: {fixed['дата_начала']}..{fixed['дата_конца']}, "
            f"обл: {fixed['случаев_область']} ({fixed['показатель_область']}), "
            f"гор: {fixed['случаев_ульяновск']} ({fixed['показатель_ульяновск']})"
        )
        for col, val in fixed.items():
            if val is not None:
                df.loc[idx, col] = val
            elif col in ("случаев_область", "случаев_ульяновск") and idx in (81, 82, 83, 84, 85, 86, 87):
                # Сбрасываем ошибочное число случаев от другой инфекции, если по ОРВИ оно не указано
                df.loc[idx, col] = None

        time.sleep(PAUSE)

    # Удаляем записи, не относящиеся к 2024-2026 гг. (например, старые обзоры 64xxx)
    df["год_недели"] = pd.to_numeric(df["год_недели"], errors="coerce")
    before_filter = len(df)
    df = df[df["год_недели"].isin(YEARS)].copy()
    print(f"Отфильтровано записей вне {sorted(YEARS)}: {before_filter - len(df)}")

    # Добавляем 49-ю неделю 2026 года из файла 'Примеры сводок.txt' (пример № 1), если её нет
    if "2026-11-30" not in set(df["дата_начала"].dropna()):
        week49_row = {
            "регион": "Ульяновская область",
            "болезнь": "ОРВИ и грипп",
            "год_недели": 2026,
            "неделя_по_тексту": 49,
            "iso_неделя": 49,
            "дата_начала": "2026-11-30",
            "дата_конца": "2026-12-06",
            "случаев_область": None,
            "показатель_область": 100.79,
            "единица_область": "на 10 тыс. (в тексте сайта опечатка 'на 100 тыс.')",
            "случаев_ульяновск": None,
            "показатель_ульяновск": 127.77,
            "единица_ульяновск": "на 10 тыс. (в тексте сайта опечатка 'на 100 тыс.')",
            "источник": "Управление Роспотребнадзора по Ульяновской области (Примеры сводок.txt)",
            "дата_выгрузки": dt.date.today().isoformat(),
            "ссылка": "manual_from_examples_week_49_2026",
        }
        df = pd.concat([df, pd.DataFrame([week49_row])], ignore_index=True)
        print("Добавлена 49-я неделя 2026 г. (2026-11-30..2026-12-06) из примеров сводок.")

    # Сортировка и удаление дублей по дате начала недели
    df = (
        df.sort_values(["дата_начала", "ссылка"])
        .drop_duplicates(subset=["дата_начала"], keep="last")
        .reset_index(drop=True)
    )

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
    df.to_excel(CLEAN_XLSX, index=False)

    print(f"\nГотово! Сохранено {len(df)} очищенных недель в:")
    print(f"  - {CLEAN_CSV}")
    print(f"  - {CLEAN_XLSX}")

    # Итоговая проверка после очистки
    bad = df[
        df["случаев_область"].notna()
        & df["случаев_ульяновск"].notna()
        & (df["случаев_ульяновск"] > df["случаев_область"])
    ]
    print(f"\nОсталось строк без даты: {df['дата_начала'].isna().sum()}")
    print(f"Осталось аномалий случаев (город > область): {len(bad)}")
    print(f"Пропуски в целевом показателе (показатель_область): {df['показатель_область'].isna().sum()}")
    print(f"Пропуски в показателе города (показатель_ульяновск): {df['показатель_ульяновск'].isna().sum()}")


if __name__ == "__main__":
    main()