CREATE TABLE IF NOT EXISTS master_dataset (
    -- Идентификаторы и календарь (6)
    дата_начала             DATE NOT NULL,
    дата_конца              DATE NOT NULL,
    год_недели              INTEGER NOT NULL,
    iso_неделя              SMALLINT NOT NULL CHECK (iso_неделя BETWEEN 1 AND 53),
    регион                  TEXT NOT NULL,
    болезнь                 TEXT NOT NULL,

    -- Медицинская статистика (4)
    случаев_область         DOUBLE PRECISION,
    показатель_область      DOUBLE PRECISION NOT NULL CHECK (показатель_область >= 0),
    случаев_ульяновск       DOUBLE PRECISION,
    показатель_ульяновск    DOUBLE PRECISION CHECK (показатель_ульяновск >= 0),

    -- Поисковый спрос Wordstat за неделю t (7)
    ws_грипп                DOUBLE PRECISION NOT NULL CHECK (ws_грипп >= 0),
    ws_орви                 DOUBLE PRECISION NOT NULL CHECK (ws_орви >= 0),
    ws_температура          DOUBLE PRECISION NOT NULL CHECK (ws_температура >= 0),
    ws_кашель               DOUBLE PRECISION NOT NULL CHECK (ws_кашель >= 0),
    ws_насморк              DOUBLE PRECISION NOT NULL CHECK (ws_насморк >= 0),
    ws_боль_в_горле         DOUBLE PRECISION NOT NULL CHECK (ws_боль_в_горле >= 0),
    ws_сумма                DOUBLE PRECISION NOT NULL CHECK (ws_сумма >= 0),

    -- Лаги Wordstat t-1..t-3 (21)
    ws_грипп_lag_1          DOUBLE PRECISION,
    ws_грипп_lag_2          DOUBLE PRECISION,
    ws_грипп_lag_3          DOUBLE PRECISION,
    ws_орви_lag_1           DOUBLE PRECISION,
    ws_орви_lag_2           DOUBLE PRECISION,
    ws_орви_lag_3           DOUBLE PRECISION,
    ws_температура_lag_1    DOUBLE PRECISION,
    ws_температура_lag_2    DOUBLE PRECISION,
    ws_температура_lag_3    DOUBLE PRECISION,
    ws_кашель_lag_1         DOUBLE PRECISION,
    ws_кашель_lag_2         DOUBLE PRECISION,
    ws_кашель_lag_3         DOUBLE PRECISION,
    ws_насморк_lag_1        DOUBLE PRECISION,
    ws_насморк_lag_2        DOUBLE PRECISION,
    ws_насморк_lag_3        DOUBLE PRECISION,
    ws_боль_в_горле_lag_1   DOUBLE PRECISION,
    ws_боль_в_горле_lag_2   DOUBLE PRECISION,
    ws_боль_в_горле_lag_3   DOUBLE PRECISION,
    ws_сумма_lag_1          DOUBLE PRECISION,
    ws_сумма_lag_2          DOUBLE PRECISION,
    ws_сумма_lag_3          DOUBLE PRECISION,

    -- Авторегрессия заболеваемости (7)
    target_lag_1            DOUBLE PRECISION,
    target_lag_2            DOUBLE PRECISION,
    target_lag_3            DOUBLE PRECISION,
    target_lag_4            DOUBLE PRECISION,
    target_roll_mean_2      DOUBLE PRECISION,
    target_roll_mean_4      DOUBLE PRECISION,
    target_diff_1           DOUBLE PRECISION,

    -- Сезонность и служебные флаги (3)
    week_sin                DOUBLE PRECISION NOT NULL,
    week_cos                DOUBLE PRECISION NOT NULL,
    is_imputed              SMALLINT NOT NULL CHECK (is_imputed IN (0, 1)),

    PRIMARY KEY (регион, дата_начала)
);