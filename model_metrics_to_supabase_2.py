import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

# Параметры подключения к Supabase
# ВАЖНО: для psycopg2.connect пароль пишется в обычном виде, БЕЗ quote_plus(...)
DB_USER = "postgres.qrelrivvxbcawixahafz"
DB_PASS = "7S/KGeigBWNUY89"
DB_HOST = "aws-0-eu-central-1.pooler.supabase.com"
DB_PORT = "5432"
DB_NAME = "postgres"

FILE_PATH = r"C:\Users\123\Downloads\FluViewPhase2Data\reports\final\metrics_all_models_summary_final.csv"
BATCH_SIZE = 50

# Читаем CSV как текст и нормализуем имена колонок
raw_metrics = pd.read_csv(FILE_PATH, dtype=str, sep=",", encoding="utf-8-sig")
raw_metrics.columns = raw_metrics.columns.str.strip().str.replace(" ", "_", regex=False)

print("Колонки:", list(raw_metrics.columns))
print("Всего строк в CSV:", len(raw_metrics))

REQUIRED_COLS = ["Модель", "Горизонт_нед", "MAE", "RMSE", "MAPE_%"]
missing_cols = [c for c in REQUIRED_COLS if c not in raw_metrics.columns]
if missing_cols:
    raise ValueError(f"Отсутствуют обязательные колонки: {missing_cols}")

if "Выборка" not in raw_metrics.columns:
    raw_metrics["Выборка"] = "Test"

def clean_str(val):
    if pd.isna(val):
        return None
    s = str(val).strip()
    return s if s != "" else None

def to_numeric_col(series):
    cleaned = (
        series.astype(str)
        .str.replace("\u00a0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"": None, "nan": None, "None": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")

horizon_num = to_numeric_col(raw_metrics["Горизонт_нед"])
mae_num = to_numeric_col(raw_metrics["MAE"])
rmse_num = to_numeric_col(raw_metrics["RMSE"])
mape_num = to_numeric_col(raw_metrics["MAPE_%"])

rows = [
    (
        clean_str(mdl),
        int(round(h)) if pd.notna(h) else None,
        clean_str(spl),
        float(mae) if pd.notna(mae) else None,
        float(rmse) if pd.notna(rmse) else None,
        float(mape) if pd.notna(mape) else None,
    )
    for mdl, h, spl, mae, rmse, mape in zip(
        raw_metrics["Модель"],
        horizon_num,
        raw_metrics["Выборка"],
        mae_num,
        rmse_num,
        mape_num,
    )
]

OUT_COLS = ["модель", "горизонт_нед", "выборка", "mae", "rmse", "mape_pct"]
for col_name, idx in zip(OUT_COLS, range(len(OUT_COLS))):
    n_null = sum(r[idx] is None for r in rows)
    if n_null:
        raise ValueError(f"В колонке '{col_name}' обнаружено пустых значений: {n_null}")

dup_cnt = int(pd.DataFrame(rows, columns=OUT_COLS).duplicated(subset=["модель", "горизонт_нед"]).sum())
if dup_cnt:
    raise ValueError(f"Обнаружены дубли первичного ключа (модель, горизонт_нед): {dup_cnt}")

insert_sql = """
    INSERT INTO public.model_metrics_2 (
        "модель", "горизонт_нед", "выборка", "mae", "rmse", "mape_pct"
    )
    VALUES %s
"""

conn = psycopg2.connect(
    host=DB_HOST,
    port=DB_PORT,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASS,
    sslmode="require",
    connect_timeout=15,
    keepalives=1,
    keepalives_idle=20,
    keepalives_interval=10,
    keepalives_count=5,
)
try:
    with conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE public.model_metrics_2;")
            print("Таблица очищена, начинаю пакетную загрузку...")
            for start in range(0, len(rows), BATCH_SIZE):
                batch = rows[start : start + BATCH_SIZE]
                execute_values(cur, insert_sql, batch, page_size=BATCH_SIZE)
                print(f"Отправлено {min(start + BATCH_SIZE, len(rows))} / {len(rows)} строк...")
finally:
    conn.close()

print(f"\nmodel_metrics_2: успешно обновлено {len(rows)} строк.")