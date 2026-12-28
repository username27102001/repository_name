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

FILE_PATH = r"C:\Users\123\Downloads\FluViewPhase2Data\reports\final\model_predictions_final.csv"
BATCH_SIZE = 50

# Читаем CSV как текст и нормализуем имена колонок
raw_preds = pd.read_csv(FILE_PATH, dtype=str, sep=",", encoding="utf-8-sig")
raw_preds.columns = raw_preds.columns.str.strip().str.replace(" ", "_", regex=False)

print("Колонки:", list(raw_preds.columns))
print("Всего строк в CSV:", len(raw_preds))

REQUIRED_COLS = [
    "дата_начала",
    "дата_базы",
    "регион",
    "болезнь",
    "модель",
    "горизонт_нед",
    "выборка",
    "факт",
    "прогноз",
]
missing_cols = [c for c in REQUIRED_COLS if c not in raw_preds.columns]
if missing_cols:
    raise ValueError(f"Отсутствуют обязательные колонки: {missing_cols}")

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

# Приводим числовые колонки
horizon_num = to_numeric_col(raw_preds["горизонт_нед"])
fact_num = to_numeric_col(raw_preds["факт"])
pred_num = to_numeric_col(raw_preds["прогноз"])

# Приводим "дата_начала" и "дата_базы" к datetime.date
for col in ["дата_начала", "дата_базы"]:
    col_clean = raw_preds[col].str.strip().replace("", None)
    non_null = col_clean.dropna()
    if not non_null.empty:
        is_iso = non_null.str.match(r"^\d{4}-\d{2}-\d{2}").all()
        dt = pd.to_datetime(col_clean, dayfirst=not is_iso, errors="coerce")
        if dt.notna().sum() == len(non_null):
            raw_preds[col] = [x.date() if pd.notna(x) else None for x in dt]
        else:
            raise ValueError(f"Не удалось распознать даты в колонке '{col}'.")
    else:
        raw_preds[col] = None

rows = [
    (
        d_target if pd.notna(d_target) else None,
        d_base if pd.notna(d_base) else None,
        clean_str(reg),
        clean_str(dis),
        clean_str(mdl),
        int(round(h)) if pd.notna(h) else None,
        clean_str(spl),
        float(fact) if pd.notna(fact) else None,
        float(pred) if pd.notna(pred) else None,
    )
    for d_target, d_base, reg, dis, mdl, h, spl, fact, pred in zip(
        raw_preds["дата_начала"],
        raw_preds["дата_базы"],
        raw_preds["регион"],
        raw_preds["болезнь"],
        raw_preds["модель"],
        horizon_num,
        raw_preds["выборка"],
        fact_num,
        pred_num,
    )
]

for col_name, idx in zip(REQUIRED_COLS, range(len(REQUIRED_COLS))):
    n_null = sum(r[idx] is None for r in rows)
    if n_null:
        raise ValueError(f"В колонке '{col_name}' обнаружено пустых значений: {n_null}")

pk_cols = ["регион", "болезнь", "дата_начала", "модель", "горизонт_нед"]
dup_cnt = int(pd.DataFrame(rows, columns=REQUIRED_COLS).duplicated(subset=pk_cols).sum())
if dup_cnt:
    raise ValueError(f"Обнаружены дубли первичного ключа: {dup_cnt}")

insert_sql = """
    INSERT INTO public.model_predictions_2 (
        "дата_начала", "дата_базы", "регион", "болезнь",
        "модель", "горизонт_нед", "выборка", "факт", "прогноз"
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
            cur.execute("TRUNCATE TABLE public.model_predictions_2;")
            print("Таблица очищена, начинаю пакетную загрузку...")
            for start in range(0, len(rows), BATCH_SIZE):
                batch = rows[start : start + BATCH_SIZE]
                execute_values(cur, insert_sql, batch, page_size=BATCH_SIZE)
                print(f"Отправлено {min(start + BATCH_SIZE, len(rows))} / {len(rows)} строк...")
finally:
    conn.close()

print(f"\nmodel_predictions_2: успешно загружено {len(rows)} строк.")