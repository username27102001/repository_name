SELECT
    "дата_начала"::timestamp AS "time",
    "показатель_область" AS "Заболеваемость (область, на 10 тыс.)",
    "ws_орви" AS "Wordstat: ОРВИ",
    "ws_грипп" AS "Wordstat: грипп"
FROM public.master_dataset
WHERE $__timeFilter("дата_начала"::timestamp)
ORDER BY "time";