# -*- coding: utf-8 -*-
import re
import datetime as dt
from pathlib import Path
import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CLEAN_CSV = Path("data/processed/flu_ulyanovsk_clean.csv")
CLEAN_XLSX = Path("data/processed/flu_ulyanovsk_clean.xlsx")

df = pd.read_csv(CLEAN_CSV)

# 1. Выравниваем все недели на сетку понедельник - воскресенье (ISO-неделя)
def align_to_monday(row):
    d = dt.date.fromisoformat(str(row["дата_начала"]))
    mon = d - dt.timedelta(days=d.weekday())
    sun = mon + dt.timedelta(days=6)
    iso_y, iso_w, _ = mon.isocalendar()
    return pd.Series([iso_y, iso_w, mon.isoformat(), sun.isoformat()])

df[["год_недели", "iso_неделя", "дата_начала", "дата_конца"]] = df.apply(align_to_monday, axis=1)

# 2. Убираем ошибочные двузначные/однозначные числа случаев в Ульяновске (от других инфекций)
df.loc[df["случаев_ульяновск"] < 500, "случаев_ульяновск"] = None

# 3. Точечно перепроверяем 2 ссылки с аномальным показателем города (81024 и 81270)
for target_id in ["81024", "81270"]:
    mask = df["ссылка"].astype(str).str.contains(target_id)
    if not mask.any():
        continue
    url = df.loc[mask, "ссылка"].iloc[0]
    r = requests.get(url, verify=False, timeout=20)
    text = re.sub(r"\s+", " ", BeautifulSoup(r.text, "lxml").get_text(" "))
    m = re.search(r"Ульяновск[еу].{0,260}", text)
    snippet = m.group(0) if m else ""
    print(f"[{target_id}] Текст на сайте: {snippet}")

    # Ищем интенсивный показатель (исключая проценты отклонения от эпидпорога)
    rate_m = re.search(
        r"интенсивный\s+показатель(?:\s+на\s+\d+\s*тыс\.?\s*(?:населения)?)?\s*[-–—:]?\s*(\d+(?:[.,]\d+)?)(?!\s*%)",
        snippet,
        re.IGNORECASE,
    )
    if rate_m:
        val = float(rate_m.group(1).replace(",", "."))
        df.loc[mask, "показатель_ульяновск"] = val if val > 15 else None
    else:
        df.loc[mask, "показатель_ульяновск"] = None

# 4. Пересортировка и сохранение
df = (
    df.sort_values("дата_начала")
    .drop_duplicates(subset=["дата_начала"], keep="last")
    .reset_index(drop=True)
)
df.to_csv(CLEAN_CSV, index=False, encoding="utf-8-sig")
df.to_excel(CLEAN_XLSX, index=False)

print(f"\nИтого строк: {len(df)}, диапазон: {df['дата_начала'].min()} .. {df['дата_конца'].max()}")
print(f"Все даты начинаются с понедельника: {(pd.to_datetime(df['дата_начала']).dt.weekday == 0).all()}")
print(f"Пропуски показатель_область: {df['показатель_область'].isna().sum()}")
print(f"Пропуски показатель_ульяновск: {df['показатель_ульяновск'].isna().sum()}")