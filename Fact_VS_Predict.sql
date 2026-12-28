SELECT
    "дата_начала"::timestamp AS "time",
    'Факт (Роспотребнадзор)'::text AS metric,
    MAX("факт")::double precision AS value
FROM public.model_predictions_2
WHERE "горизонт_нед" = $horizon
  AND "выборка" IN (${split:singlequote})
  AND $__timeFilter("дата_начала"::timestamp)
GROUP BY "дата_начала"

UNION ALL

SELECT
    "дата_начала"::timestamp AS "time",
    "модель"::text AS metric,
    "прогноз"::double precision AS value
FROM public.model_predictions_2
WHERE "горизонт_нед" = $horizon
  AND "модель" IN (${model:singlequote})
  AND "выборка" IN (${split:singlequote})
  AND $__timeFilter("дата_начала"::timestamp)

ORDER BY "time", metric;