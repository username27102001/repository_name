SELECT
    "модель" AS "Лучшая модель",
    ROUND("mae"::numeric, 2) AS "MAE",
    ROUND("rmse"::numeric, 2) AS "RMSE",
    ROUND("mape_pct"::numeric, 2) AS "MAPE (%)"
FROM public.model_metrics_2
WHERE "горизонт_нед" = $horizon
  AND "выборка" = 'Test'
ORDER BY "mae" ASC
LIMIT 1;