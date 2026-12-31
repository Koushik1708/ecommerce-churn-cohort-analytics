-- Monthly Revenue, Repeat Purchase Rate, CLV & Churn KPIs (PostgreSQL)

WITH monthly_orders AS (
    SELECT
        DATE_TRUNC('month', order_date)::date AS month,
        COUNT(DISTINCT order_id) AS total_orders,
        COUNT(DISTINCT customer_id) AS active_customers,
        SUM(order_amount) AS gross_revenue,
        AVG(order_amount) AS aov
    FROM orders
    WHERE status = 'completed'
    GROUP BY DATE_TRUNC('month', order_date)::date
)
SELECT
    m.month,
    m.total_orders,
    m.active_customers,
    ROUND(m.gross_revenue::numeric, 2) AS gross_revenue,
    ROUND(m.aov::numeric, 2) AS aov,
    ROUND((m.gross_revenue / NULLIF(m.active_customers, 0))::numeric, 2) AS arpu,
    LAG(ROUND(m.gross_revenue::numeric, 2)) OVER (ORDER BY m.month) AS prev_month_revenue,
    ROUND(
        100.0 * (m.gross_revenue - LAG(m.gross_revenue) OVER (ORDER BY m.month))
        / NULLIF(LAG(m.gross_revenue) OVER (ORDER BY m.month), 0),
        2
    ) AS mom_growth_pct
FROM monthly_orders m
ORDER BY m.month;
