SELECT
    "модель" AS "Модель",
    ROUND(MAX(CASE WHEN "горизонт_нед" = 1 THEN "mae" END)::numeric, 2) AS "h = 1",
    ROUND(MAX(CASE WHEN "горизонт_нед" = 2 THEN "mae" END)::numeric, 2) AS "h = 2",
    ROUND(MAX(CASE WHEN "горизонт_нед" = 3 THEN "mae" END)::numeric, 2) AS "h = 3",
    ROUND(MAX(CASE WHEN "горизонт_нед" = 4 THEN "mae" END)::numeric, 2) AS "h = 4",
    ROUND(AVG("mae")::numeric, 2) AS "Среднее MAE"
FROM public.model_metrics_2
WHERE "выборка" = 'Test'
GROUP BY "модель"
ORDER BY "Среднее MAE" ASC;