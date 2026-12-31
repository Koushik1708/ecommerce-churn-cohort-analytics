-- Monthly Cohort Retention Matrix (PostgreSQL)

WITH first_purchase AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', MIN(order_date))::date AS cohort_month
    FROM orders
    WHERE status = 'completed'
    GROUP BY customer_id
),
activity AS (
    SELECT DISTINCT
        o.customer_id,
        fp.cohort_month,
        DATE_TRUNC('month', o.order_date)::date AS order_month,
        (
            (EXTRACT(YEAR FROM o.order_date) - EXTRACT(YEAR FROM fp.cohort_month)) * 12
            + (EXTRACT(MONTH FROM o.order_date) - EXTRACT(MONTH FROM fp.cohort_month))
        )::int AS months_since_first
    FROM orders o
    JOIN first_purchase fp ON fp.customer_id = o.customer_id
    WHERE o.status = 'completed'
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT customer_id) AS cohort_size
    FROM first_purchase
    GROUP BY cohort_month
)
SELECT
    a.cohort_month,
    cs.cohort_size,
    a.months_since_first,
    COUNT(DISTINCT a.customer_id) AS active_customers,
    ROUND(100.0 * COUNT(DISTINCT a.customer_id) / NULLIF(cs.cohort_size, 0), 2) AS retention_pct
FROM activity a
JOIN cohort_sizes cs ON cs.cohort_month = a.cohort_month
GROUP BY a.cohort_month, cs.cohort_size, a.months_since_first
ORDER BY a.cohort_month, a.months_since_first;
