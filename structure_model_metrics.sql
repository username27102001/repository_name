CREATE TABLE IF NOT EXISTS model_metrics_2 (
    модель          TEXT NOT NULL,
    горизонт_нед    SMALLINT NOT NULL CHECK (горизонт_нед BETWEEN 1 AND 4),
    выборка         TEXT NOT NULL DEFAULT 'Test',
    mae             DOUBLE PRECISION CHECK (mae >= 0),
    rmse            DOUBLE PRECISION CHECK (rmse >= 0),
    mape_pct        DOUBLE PRECISION CHECK (mape_pct >= 0),

    PRIMARY KEY (модель, горизонт_нед)
);