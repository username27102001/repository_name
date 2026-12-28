CREATE TABLE IF NOT EXISTS raw_wordstat (
    id              BIGSERIAL PRIMARY KEY,
    регион          TEXT NOT NULL,
    дата            DATE NOT NULL,
    запрос          TEXT NOT NULL,
    частота         INTEGER CHECK (частота >= 0),
    источник        TEXT,
    "дата выгрузки" TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_raw_wordstat_region_date_query
    ON raw_wordstat (регион, дата, запрос);