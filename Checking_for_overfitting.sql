SELECT
    "модель" AS "Модель",
    "выборка" AS "Выборка",
    COUNT(*) AS "Недель",
    ROUND(AVG(ABS("факт" - "прогноз"))::numeric, 2) AS "MAE",
    ROUND(SQRT(AVG(POWER("факт" - "прогноз", 2)))::numeric, 2) AS "RMSE",
    ROUND(AVG(ABS("факт" - "прогноз") / NULLIF("факт", 0) * 100)::numeric, 2) AS "MAPE (%)"
FROM public.model_predictions_2
WHERE "горизонт_нед" = $horizon
  AND "модель" IN (${model:singlequote})
GROUP BY "модель", "выборка"
ORDER BY "модель", CASE "выборка" WHEN 'Train' THEN 1 WHEN 'Validation' THEN 2 WHEN 'Test' THEN 3 END;