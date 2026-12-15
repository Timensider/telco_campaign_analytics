-- Campaign KPIs (DuckDB). Tables are loaded by src/s05_analyse.py.
-- The same logic in BigQuery standard SQL is in sql/bigquery/.

-- 1) Channel funnel: sent -> delivered -> engaged (opened/read/seen/viewed) -> clicked
CREATE OR REPLACE TABLE kpi_channel_funnel AS
SELECT
    channel,
    COUNT(DISTINCT customer_id)                              AS customers_reached,
    COUNT(*)                                                 AS touches_sent,
    COUNT(*) FILTER (WHERE delivered)                        AS delivered,
    COUNT(*) FILTER (WHERE engaged)                          AS engaged,
    COUNT(*) FILTER (WHERE clicked)                          AS clicks,
    ROUND(SUM(cost), 2)                                      AS cost_usd,
    ROUND(COUNT(*) FILTER (WHERE delivered) / COUNT(*), 4)   AS delivery_rate,
    ROUND(COUNT(*) FILTER (WHERE engaged)
          / NULLIF(COUNT(*) FILTER (WHERE delivered), 0), 4) AS engagement_rate,
    ROUND(COUNT(*) FILTER (WHERE clicked)
          / NULLIF(COUNT(*) FILTER (WHERE delivered), 0), 4) AS ctr,
    ROUND(COUNT(*) FILTER (WHERE clicked)
          / NULLIF(COUNT(*) FILTER (WHERE engaged), 0), 4)   AS click_to_engage_rate,
    ROUND(SUM(cost) / NULLIF(COUNT(*) FILTER (WHERE clicked), 0), 2) AS cost_per_click
FROM touches
GROUP BY channel
ORDER BY channel;

-- 2) Cross-sell: targeted vs holdout conversion (the only unbiased read of total lift)
CREATE OR REPLACE TABLE kpi_crosssell_groups AS
SELECT
    a."group",
    COUNT(*)                                  AS customers,
    COUNT(c.customer_id)                      AS conversions,
    ROUND(COUNT(c.customer_id) / COUNT(*), 4) AS conversion_rate
FROM xs_assignment a
LEFT JOIN conversions c USING (customer_id)
GROUP BY a."group";

-- 3) Customer funnel: how far each targeted customer got, best stage reached
CREATE OR REPLACE TABLE kpi_customer_funnel AS
WITH per_customer AS (
    SELECT a.customer_id,
           BOOL_OR(t.delivered) AS any_delivered,
           BOOL_OR(t.engaged)   AS any_engaged,
           BOOL_OR(t.clicked)   AS any_click,
           BOOL_OR(c.customer_id IS NOT NULL) AS converted
    FROM xs_assignment a
    LEFT JOIN touches t     USING (customer_id)
    LEFT JOIN conversions c USING (customer_id)
    WHERE a."group" = 'targeted'
    GROUP BY a.customer_id
)
SELECT 'targeted' AS stage, COUNT(*) AS customers FROM per_customer
UNION ALL SELECT 'delivered', COUNT(*) FILTER (WHERE any_delivered) FROM per_customer
UNION ALL SELECT 'engaged',   COUNT(*) FILTER (WHERE any_engaged)   FROM per_customer
UNION ALL SELECT 'clicked',   COUNT(*) FILTER (WHERE any_click)     FROM per_customer
UNION ALL SELECT 'converted after a click', COUNT(*) FILTER (WHERE converted AND any_click) FROM per_customer
-- Not a funnel stage: conversions with no click (SMS text, social views, or organic).
UNION ALL SELECT 'converted without a click', COUNT(*) FILTER (WHERE converted AND NOT COALESCE(any_click, FALSE)) FROM per_customer;

-- 4) Retention experiment by segment
CREATE OR REPLACE TABLE kpi_retention_by_segment AS
SELECT
    s.segment,
    r."group",
    COUNT(*)                         AS customers,
    SUM(r.churned_90d)               AS churners,
    ROUND(AVG(r.churned_90d), 4)     AS churn_rate_90d,
    ROUND(SUM(r.discount_cost + r.contact_cost), 2) AS cost_usd,
    ROUND(AVG(sc.clv), 2)            AS mean_clv
FROM retention r
JOIN segments s USING (customer_id)
JOIN scores  sc USING (customer_id)
GROUP BY s.segment, r."group"
ORDER BY s.segment, r."group";

-- 5) Segment summary for the dashboard
CREATE OR REPLACE TABLE kpi_segment_summary AS
SELECT
    s.segment,
    COUNT(*)                          AS customers,
    ROUND(AVG(c.arpu), 2)             AS arpu,
    ROUND(AVG(c.tenure), 1)           AS avg_tenure_months,
    ROUND(AVG(c.churned), 4)          AS churn_rate,
    ROUND(AVG(sc.clv), 2)             AS clv_mean,
    ROUND(SUM(sc.clv), 0)             AS clv_total
FROM customers c
JOIN segments s USING (customer_id)
JOIN scores  sc USING (customer_id)
GROUP BY s.segment
ORDER BY clv_total DESC;
