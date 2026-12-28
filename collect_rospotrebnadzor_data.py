# -*- coding: utf-8 -*-
"""
Сбор еженедельных данных по заболеваемости ОРВИ и гриппом из сводок
Управления Роспотребнадзора по Ульяновской области.

Поддерживает:
  - сводки с числом случаев и интенсивным показателем в скобках;
  - сводки только с интенсивным показателем без скобок (формат с 49-й недели 2026 г.);
  - фиксацию заявленной единицы измерения («на 10 тыс.» / «на 100 тыс.»);
  - инкрементальное дозаполнение без потери ранее собранных данных;
  - выгрузку в CSV/XLSX и формирование справочника источников по требованиям курса.
"""

import json
import re
import time
import datetime as dt
from pathlib import Path

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ---------------- Настройки ----------------
BASE = "https://73.rospotrebnadzor.ru"
ARCHIVE_URL = BASE + "/content/123/"

YEARS = {2024, 2025, 2026}
OUT_DIR = Path("data/raw")
OUT_CSV = OUT_DIR / "flu_ulyanovsk.csv"
OUT_XLSX = OUT_DIR / "flu_ulyanovsk.xlsx"
STATE_FILE = OUT_DIR / "flu_ulyanovsk_state.json"
CATALOG_FILE = OUT_DIR / "sources_catalog.csv"

PAUSE = 1.2
MAX_ARCHIVE_PAGES = 90
SAVE_EVERY = 10  # как часто сбрасывать прогресс на диск

REGION_NAME = "Ульяновская область"
DISEASE_NAME = "ОРВИ и грипп"
SOURCE_NAME = "Управление Роспотребнадзора по Ульяновской области"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
    "Referer": BASE + "/",
    "Connection": "keep-alive",
}

# ---------------- Регулярные выражения ----------------
RE_TITLE_DATES = re.compile(
    r"за период с\s+(\d{2}\.\d{2}\.\d{4})\s*г?\.?\s*по\s+(\d{2}\.\d{2}\.\d{4})",
    re.IGNORECASE,
)
RE_WEEK = re.compile(
    r"(\d{1,2})\s*[-–—]?\s*(?:ю|я|е|й)?\s*недел\w*\s+(\d{4})\s*г?\.?\s*\(\s*"
    r"(\d{2}\.\d{2}\.\d{4})\s*г?\.?\s*[-–—]\s*(\d{2}\.\d{2}\.\d{4})\s*г?\.?\s*\)",
    re.IGNORECASE,
)
RE_CITY_START = re.compile(r"(?:В|По)\s+г\.?\s*Ульяновск[еу]\b", re.IGNORECASE)

RE_CASES = re.compile(
    r"зарегистрировано\s+([\d\s\u00a0]+)\s+случа(?:ев|я|й)",
    re.IGNORECASE,
)
# Формат А: (интенсивный показатель [на 10 тыс. населения –] 83,26)
RE_RATE_PAREN = re.compile(
    r"интенсивный\s+показатель"
    r"(?:\s+на\s+(\d+)\s*тыс\.?\s*(?:населения)?)?"
    r"\s*[-–—:]?\s*(\d+(?:[.,]\d+)?)",
    re.IGNORECASE,
)
# Формат Б: показатель заболеваемости ОРВИ и гриппом составил 100,79 на 100 тыс. населения
RE_RATE_INLINE = re.compile(
    r"показатель\s+заболеваемости[^.!?]*?составил\s*"
    r"(\d+(?:[.,]\d+)?)\s*(?:на\s+(\d+)\s*тыс\.?\s*(?:населения)?)?",
    re.IGNORECASE,
)
RE_ARTICLE_HREF = re.compile(r"^/content/123/\d+/?$")


# ---------------- Утилиты преобразования ----------------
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


def extract_metrics(chunk: str, default_unit: str = "на 10 тыс."):
    """Извлекает число случаев, интенсивный показатель и его размерность из фрагмента текста."""
    if not chunk:
        return None, None, None

    cases = None
    m_cases = RE_CASES.search(chunk)
    if m_cases:
        cases = to_int(m_cases.group(1))

    rate = None
    unit = None

    m_paren = RE_RATE_PAREN.search(chunk)
    if m_paren:
        denom = m_paren.group(1)
        rate = to_float(m_paren.group(2))
        unit = f"на {denom} тыс." if denom else default_unit
    else:
        m_inline = RE_RATE_INLINE.search(chunk)
        if m_inline:
            rate = to_float(m_inline.group(1))
            denom = m_inline.group(2)
            unit = f"на {denom} тыс." if denom else default_unit

    if cases is None and rate is None:
        return None, None, None

    return cases, rate, unit


# ---------------- HTTP ----------------
session = requests.Session()
session.verify = False
session.headers.update(HEADERS)


def fetch(url: str, tries: int = 4):
    last_err = None
    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, timeout=40)
            if r.status_code == 200 and len(r.content) > 1500:
                return r.text
            last_err = f"HTTP {r.status_code}, длина {len(r.content)}"
            if r.status_code in (403, 429, 503):
                time.sleep(5 * attempt)
                continue
            return None
        except requests.RequestException as e:
            last_err = str(e)
            time.sleep(3 * attempt)
    print(f"    ! Не удалось открыть {url}: {last_err}")
    return None


# ---------------- Состояние и сохранение ----------------
def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"done": []}


def save_state(state: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_existing_df() -> pd.DataFrame:
    if OUT_CSV.exists():
        return pd.read_csv(OUT_CSV)
    if OUT_XLSX.exists():
        return pd.read_excel(OUT_XLSX)
    return pd.DataFrame()


def finalize_and_save(df_old: pd.DataFrame, new_rows: list) -> pd.DataFrame:
    """Объединяет старые и новые записи, удаляет дубли и сохраняет CSV/XLSX."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_new = pd.DataFrame(new_rows)
    df = pd.concat([df_old, df_new], ignore_index=True)
    if df.empty:
        return df

    # Ключ дедупликации: период недели, а при отсутствии дат — ссылка на выпуск
    df["_dedup_key"] = df.apply(
        lambda r: (
            f"{r['дата_начала']}_{r['дата_конца']}"
            if pd.notna(r.get("дата_начала")) and pd.notna(r.get("дата_конца"))
            else str(r.get("ссылка", ""))
        ),
        axis=1,
    )
    df = (
        df.drop_duplicates(subset=["_dedup_key"], keep="last")
        .drop(columns=["_dedup_key"])
        .sort_values(
            by=["год_недели", "неделя_по_тексту", "дата_начала"],
            na_position="last",
        )
        .reset_index(drop=True)
    )

    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    df.to_excel(OUT_XLSX, index=False)
    return df


def update_sources_catalog(df: pd.DataFrame):
    """Формирует/обновляет справочник источников по структуре Приложения A."""
    if df.empty:
        return

    min_date = df["дата_начала"].dropna().min()
    max_date = df["дата_конца"].dropna().max()
    period_str = f"{min_date} — {max_date}" if min_date and max_date else ""
    unload_date = dt.date.today().isoformat()

    entry = pd.DataFrame(
        [
            {
                "Источник": SOURCE_NAME,
                "Показатель": "Заболеваемость ОРВИ и гриппом (случаи и интенсивный показатель)",
                "Регионы": f"{REGION_NAME} (область и г. Ульяновск)",
                "Период": period_str,
                "Дата выгрузки": unload_date,
                "Файл": f"{OUT_CSV.as_posix()}; {OUT_XLSX.as_posix()}",
            }
        ]
    )

    if CATALOG_FILE.exists():
        cat = pd.read_csv(CATALOG_FILE)
        cat = cat[cat["Источник"] != SOURCE_NAME]
        cat = pd.concat([cat, entry], ignore_index=True)
    else:
        cat = entry

    cat.to_csv(CATALOG_FILE, index=False, encoding="utf-8-sig")


# ---------------- Обход архива ----------------
def crawl_archive() -> dict:
    """Собирает ссылки на выпуски из архива. Возвращает {url: (title, start_date, end_date)}."""
    articles = {}
    url = ARCHIVE_URL
    seen_pages = set()

    for _ in range(MAX_ARCHIVE_PAGES):
        if not url or url in seen_pages:
            break
        seen_pages.add(url)

        html = fetch(url)
        if html is None:
            raise RuntimeError(f"Не удалось открыть страницу архива: {url}")

        soup = BeautifulSoup(html, "lxml")

        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            path = href if href.startswith("/") else None
            if not (path and RE_ARTICLE_HREF.match(path)):
                continue

            full_url = BASE + path
            title = a.get_text(" ", strip=True)
            m = RE_TITLE_DATES.search(title)
            start = end = None
            if m:
                try:
                    start = dt.datetime.strptime(m.group(1), "%d.%m.%Y").date()
                    end = dt.datetime.strptime(m.group(2), "%d.%m.%Y").date()
                except ValueError:
                    pass

            # Не перезаписываем запись с распарсенными датами пустой ссылкой (например, с картинки)
            if full_url not in articles or (articles[full_url][1] is None and start is not None):
                articles[full_url] = (title, start, end)

        next_url = None
        for a in soup.find_all("a", href=True):
            if a.get_text(" ", strip=True).startswith("След"):
                next_url = a["href"].strip()
                break

        if next_url:
            url = next_url if next_url.startswith("http") else BASE + next_url
        else:
            url = None

        time.sleep(PAUSE)

    return articles


def filter_articles(articles: dict) -> dict:
    result = {}
    for url, (title, start, end) in articles.items():
        if start is None or end is None:
            result[url] = title
        elif start.year in YEARS or end.year in YEARS:
            result[url] = title
    return result


# ---------------- Разбор выпуска ----------------
def parse_article(html: str, url: str):
    soup = BeautifulSoup(html, "lxml")
    body = re.sub(r"\s+", " ", soup.get_text(" ")).strip()

    if not re.search(r"ОРВИ|грипп", body, re.IGNORECASE):
        return None

    m_week = RE_WEEK.search(body)
    week_no = year = None
    date_from = date_to = None
    if m_week:
        week_no = int(m_week.group(1))
        year = int(m_week.group(2))
        try:
            date_from = dt.datetime.strptime(m_week.group(3), "%d.%m.%Y").date()
            date_to = dt.datetime.strptime(m_week.group(4), "%d.%m.%Y").date()
        except ValueError:
            pass

    # Разделяем текст на блок по области и предложение по г. Ульяновску
    m_city = RE_CITY_START.search(body)
    if m_city:
        region_chunk = body[: m_city.start()]
        city_tail = body[m_city.start() : m_city.start() + 350]
        city_chunk = re.split(r"(?<!\bг)(?<!\bтыс)(?<!\bчел)\.\s+", city_tail, maxsplit=1)[0]
    else:
        region_chunk = body
        city_chunk = ""

    # Берем конец областного блока (ближайший к сводке, чтобы не зацепить меню/шапку сайта)
    region_chunk = region_chunk[-600:]

    reg_cases, reg_rate, reg_unit = extract_metrics(region_chunk, default_unit="на 10 тыс.")
    city_cases, city_rate, city_unit = extract_metrics(city_chunk, default_unit="на 10 тыс.")

    if reg_cases is None and reg_rate is None and city_cases is None and city_rate is None:
        return None

    iso_week = date_from.isocalendar()[1] if date_from else None

    return {
        "регион": REGION_NAME,
        "болезнь": DISEASE_NAME,
        "год_недели": year,
        "неделя_по_тексту": week_no,
        "iso_неделя": iso_week,
        "дата_начала": date_from.isoformat() if date_from else None,
        "дата_конца": date_to.isoformat() if date_to else None,
        "случаев_область": reg_cases,
        "показатель_область": reg_rate,
        "единица_область": reg_unit,
        "случаев_ульяновск": city_cases,
        "показатель_ульяновск": city_rate,
        "единица_ульяновск": city_unit,
        "источник": SOURCE_NAME,
        "дата_выгрузки": dt.date.today().isoformat(),
        "ссылка": url,
    }


# ---------------- Контроль качества данных ----------------
def run_quality_checks(df: pd.DataFrame):
    print("\n--- Контроль качества данных ---")
    print(f"Всего уникальных записей: {len(df)}")

    nulls = df[
        [
            "год_недели",
            "неделя_по_тексту",
            "дата_начала",
            "случаев_область",
            "показатель_область",
            "случаев_ульяновск",
            "показатель_ульяновск",
        ]
    ].isna().sum()
    print("Пропуски по ключевым полям:")
    for col, cnt in nulls.items():
        print(f"  {col}: {cnt}")

    # Проверка соотношения город <= область
    both_cases = df.dropna(subset=["случаев_область", "случаев_ульяновск"])
    bad_cases = both_cases[both_cases["случаев_ульяновск"] > both_cases["случаев_область"]]
    if not bad_cases.empty:
        print(f"  ! Аномалия (случаев в городе > чем в области): {len(bad_cases)} строк")

    # Проверка смены размерности («на 10 тыс.» vs «на 100 тыс.»)
    alt_units = df[
        (df["единица_область"].notna() & (df["единица_область"] != "на 10 тыс."))
        | (df["единица_ульяновск"].notna() & (df["единица_ульяновск"] != "на 10 тыс."))
    ]
    if not alt_units.empty:
        print(f"  ! Внимание: обнаружены сводки с нестандартной единицей измерения ({len(alt_units)} шт.):")
        for _, r in alt_units.iterrows():
            print(
                f"    {r['дата_начала']}..{r['дата_конца']}: "
                f"область={r['показатель_область']} ({r['единица_область']}), "
                f"город={r['показатель_ульяновск']} ({r['единица_ульяновск']})"
            )

    # Проверка расхождения номера недели в тексте и ISO-недели
    both_weeks = df.dropna(subset=["неделя_по_тексту", "iso_неделя"])
    diff_weeks = both_weeks[both_weeks["неделя_по_тексту"].astype(int) != both_weeks["iso_неделя"].astype(int)]
    if not diff_weeks.empty:
        print(f"  ! Расхождение номера недели в тексте и ISO-календаря: {len(diff_weeks)} строк")

    # Сводка пропущенных недель по годам
    for y in sorted(YEARS):
        got = sorted(
            df.loc[df["год_недели"] == y, "неделя_по_тексту"]
            .dropna()
            .astype(int)
            .unique()
        )
        max_w = dt.date(y, 12, 28).isocalendar()[1]
        missing = [w for w in range(1, max_w + 1) if w not in got]
        print(f"\n{y}: собрано недель — {len(got)} из {max_w}")
        if missing:
            print(f"  Пропущены недели: {missing}")


# ---------------- Основной цикл ----------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state = load_state()
    done = set(state.get("done", []))
    df_existing = load_existing_df()

    print("Обхожу архив...")
    articles = crawl_archive()
    print(f"Найдено выпусков в архиве: {len(articles)}")

    todo = filter_articles(articles)
    todo = {u: t for u, t in todo.items() if u not in done}
    print(f"Новых выпусков к разбору за {sorted(YEARS)}: {len(todo)}")

    new_rows = []
    try:
        for i, (url, title) in enumerate(sorted(todo.items()), 1):
            print(f"[{i}/{len(todo)}] {title[:85]}...")
            html = fetch(url)
            if html is None:
                continue

            rec = parse_article(html, url)
            if rec is None:
                print("    - сводка по ОРВИ не распознана, пропуск")
                done.add(url)
                continue

            if rec["год_недели"] is not None and rec["год_недели"] not in YEARS:
                done.add(url)
                continue

            new_rows.append(rec)
            done.add(url)

            if len(new_rows) % SAVE_EVERY == 0:
                df_existing = finalize_and_save(df_existing, new_rows)
                new_rows.clear()
                state["done"] = sorted(done)
                save_state(state)

            time.sleep(PAUSE)
    finally:
        # Гарантированное синхронное сохранение данных и state при завершении или сбое
        df_final = finalize_and_save(df_existing, new_rows)
        state["done"] = sorted(done)
        save_state(state)

    if df_final.empty:
        print("Данные не собраны — проверьте доступность сайта или логи выше.")
        return

    update_sources_catalog(df_final)
    print(f"\nСохранено: {OUT_CSV} и {OUT_XLSX}")
    print(f"Справочник источников обновлен: {CATALOG_FILE}")
    run_quality_checks(df_final)


if __name__ == "__main__":
    main()