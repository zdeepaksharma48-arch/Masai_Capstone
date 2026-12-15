-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT p.plan_id,
       COUNT(s.subscriber_id) AS subscribers,
       ROUND(AVG(s.monthly_charges_inr), 2) AS avg_charges_inr,
       ROUND(100.0 * SUM(s.churned) / COUNT(s.subscriber_id), 2) AS churn_rate_pct
FROM plans p
INNER JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id, p.plan_name, COUNT(s.subscriber_id) AS subscribers
FROM plans p
LEFT JOIN subscribers s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents a
LEFT JOIN tickets t ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id FROM tickets WHERE category = 'router'
),
union_all_rows AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_rows AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersect_rows AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only_rows AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT
    (SELECT COUNT(*) FROM union_all_rows) AS n_union_all,
    (SELECT COUNT(*) FROM union_rows) AS n_union,
    (SELECT COUNT(*) FROM intersect_rows) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_rows) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH billing_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS n_tickets,
           AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
overall_billing AS (
    SELECT AVG(resolution_hours) AS overall_avg
    FROM tickets
    WHERE category = 'billing' AND resolution_hours IS NOT NULL
)
SELECT b.subscriber_id, b.n_tickets, ROUND(b.avg_hours, 2) AS avg_hours
FROM billing_stats b, overall_billing o
WHERE b.avg_hours > o.overall_avg
ORDER BY b.avg_hours DESC, b.subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked AS (
    SELECT city,
           subscriber_id,
           monthly_charges_inr,
           ROW_NUMBER() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC, subscriber_id ASC
           ) AS row_num,
           RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS rnk,
           DENSE_RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS dense_rnk,
           ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr,
       row_num, rnk, dense_rnk, city_avg_charges_inr
FROM ranked
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;

-- name: q08_usage_trend
WITH monthly AS (
    SELECT subscriber_id, month, data_gb
    FROM monthly_usage
    WHERE month IN ('2026-08', '2026-09', '2026-10')
),
ordered AS (
    SELECT subscriber_id,
           month,
           data_gb,
           LAG(data_gb) OVER (
               PARTITION BY subscriber_id ORDER BY month
           ) AS previous_usage,
           AVG(data_gb) OVER (
               PARTITION BY subscriber_id
               ORDER BY month
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS moving_avg
    FROM monthly
),
october AS (
    SELECT subscriber_id,
           data_gb AS usage_oct_gb,
           previous_usage AS usage_sep_gb,
           moving_avg
    FROM ordered
    WHERE month = '2026-10'
)
SELECT subscriber_id,
       ROUND(usage_oct_gb, 2) AS usage_oct_gb,
       ROUND(usage_sep_gb, 2) AS usage_sep_gb,
       ROUND(
           CASE WHEN usage_sep_gb IS NULL OR usage_sep_gb = 0 THEN NULL
                ELSE (usage_oct_gb - usage_sep_gb) * 100.0 / usage_sep_gb
           END,
           2
       ) AS usage_change_pct,
       ROUND(moving_avg, 2) AS usage_3m_avg_gb
FROM october
ORDER BY subscriber_id;

-- name: q09_features
WITH usage AS (
    WITH monthly AS (
        SELECT subscriber_id, month, data_gb
        FROM monthly_usage
        WHERE month IN ('2026-08', '2026-09', '2026-10')
    ),
    ordered AS (
        SELECT subscriber_id, month, data_gb,
               LAG(data_gb) OVER (
                   PARTITION BY subscriber_id ORDER BY month
               ) AS previous_usage,
               AVG(data_gb) OVER (
                   PARTITION BY subscriber_id
                   ORDER BY month
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
               ) AS moving_avg
        FROM monthly
    )
    SELECT subscriber_id,
           data_gb AS usage_oct_gb,
           previous_usage AS usage_sep_gb,
           ROUND(
               CASE WHEN previous_usage IS NULL OR previous_usage = 0 THEN NULL
                    ELSE (data_gb - previous_usage) * 100.0 / previous_usage
               END,
               2
           ) AS usage_change_pct,
           ROUND(moving_avg, 2) AS usage_3m_avg_gb
    FROM ordered
    WHERE month = '2026-10'
),
ticket_counts AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           ROUND(AVG(resolution_hours), 2) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_counts AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
)
SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       CASE s.autopay WHEN 1 THEN 'Yes' ELSE 'No' END AS autopay,
       tc.tickets_90d,
       tc.avg_resolution_hours,
       hp.high_priority_tickets,
       u.usage_change_pct,
       u.usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers s
INNER JOIN plans p ON p.plan_id = s.plan_id
LEFT JOIN ticket_counts tc ON tc.subscriber_id = s.subscriber_id
LEFT JOIN high_priority_counts hp ON hp.subscriber_id = s.subscriber_id
LEFT JOIN usage u ON u.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
