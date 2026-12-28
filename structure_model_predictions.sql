CREATE TABLE IF NOT EXISTS public.model_predictions_2 (
    дата_начала   DATE             NOT NULL,
    дата_базы     DATE             NOT NULL,
    регион        TEXT             NOT NULL,
    болезнь       TEXT             NOT NULL,
    модель        TEXT             NOT NULL,
    горизонт_нед  SMALLINT         NOT NULL CHECK (горизонт_нед BETWEEN 1 AND 4),
    выборка       TEXT             NOT NULL CHECK (выборка IN ('Train', 'Validation', 'Test')),
    факт          DOUBLE PRECISION NOT NULL,
    прогноз       DOUBLE PRECISION NOT NULL,
    ошибка        DOUBLE PRECISION GENERATED ALWAYS AS (факт - прогноз) STORED,
    абс_ошибка    DOUBLE PRECISION GENERATED ALWAYS AS (ABS(факт - прогноз)) STORED,
    кв_ошибка     DOUBLE PRECISION GENERATED ALWAYS AS ((факт - прогноз) * (факт - прогноз)) STORED,
    ape_pct       DOUBLE PRECISION GENERATED ALWAYS AS (
        CASE WHEN факт <> 0 THEN ABS((факт - прогноз) / факт) * 100.0::double precision END
    ) STORED,
    CONSTRAINT pk_model_predictions_2
        PRIMARY KEY (регион, болезнь, дата_начала, модель, горизонт_нед)
);

CREATE INDEX IF NOT EXISTS idx_model_predictions_model_h_split_date_2
    ON public.model_predictions_2 (модель, горизонт_нед, выборка, дата_начала);

CREATE INDEX IF NOT EXISTS idx_model_predictions_split_h_date_2
    ON public.model_predictions_2 (выборка, горизонт_нед, дата_начала);