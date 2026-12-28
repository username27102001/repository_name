SELECT
    "дата_начала"::timestamp AS "time",
    "модель"::text AS metric,
    ROUND(("прогноз" - "факт")::numeric, 2)::double precision AS value
FROM public.model_predictions_2
WHERE "горизонт_нед" = $horizon
  AND "модель" IN (${model:singlequote})
  AND "выборка" IN (${split:singlequote})
  AND $__timeFilter("дата_начала"::timestamp)
ORDER BY "time", metric;