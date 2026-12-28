WITH h_metrics AS (
    SELECT
        MIN("mae") AS best_mae,
        MAX(CASE WHEN "модель" = 'Baseline AR (без Wordstat)' THEN "mae" END) AS ar_mae,
        MAX(CASE WHEN "модель" = 'Naive (y_t)' THEN "mae" END) AS naive_mae
    FROM public.model_metrics_2
    WHERE "горизонт_нед" = $horizon
      AND "выборка" = 'Test'
)
SELECT
    ROUND(((ar_mae - best_mae) / NULLIF(ar_mae, 0) * 100)::numeric, 1) AS "Выигрыш vs Baseline AR (%)"
    --,ROUND(((naive_mae - best_mae) / NULLIF(naive_mae, 0) * 100)::numeric, 1) AS "Выигрыш vs Naive (%)"
FROM h_metrics;