WITH base AS (
    SELECT
        "горизонт_нед",
        MAX(CASE WHEN "модель" = 'Baseline AR (без Wordstat)' THEN "mae" END) AS ar_mae,
        MAX(CASE WHEN "модель" = 'Naive (y_t)' THEN "mae" END) AS naive_mae
    FROM public.model_metrics_2
    WHERE "выборка" = 'Test'
    GROUP BY "горизонт_нед"
)
SELECT
    ROW_NUMBER() OVER (ORDER BY m."mae" ASC) AS "Место",
    m."модель" AS "Модель",
    m."горизонт_нед" AS "Горизонт (нед)",
    ROUND(m."mae"::numeric, 2) AS "MAE",
    ROUND(m."rmse"::numeric, 2) AS "RMSE",
    ROUND(m."mape_pct"::numeric, 2) AS "MAPE (%)",
    ROUND(((b.ar_mae - m."mae") / NULLIF(b.ar_mae, 0) * 100)::numeric, 1) AS "Выигрыш vs Baseline AR (%)"
    --,ROUND(((b.naive_mae - m."mae") / NULLIF(b.naive_mae, 0) * 100)::numeric, 1) AS "Выигрыш vs Naive (%)"
FROM public.model_metrics_2 m
JOIN base b ON b."горизонт_нед" = m."горизонт_нед"
WHERE m."горизонт_нед" = $horizon
  AND m."выборка" = 'Test'
ORDER BY m."mae" ASC;