-- Campaign KPIs in BigQuery standard SQL.
-- Same logic as sql/duckdb/campaign_kpis.sql. Replace `telco_campaign` with your
-- dataset name if you used another one. Upload steps: docs/bigquery_steps.md.

-- 1) Channel funnel
CREATE OR REPLACE TABLE `telco_campaign.kpi_channel_funnel` AS
SELECT
  channel,
  COUNT(DISTINCT customer_id)                                    AS customers_reached,
  COUNT(*)                                                       AS touches_sent,
  COUNTIF(delivered)                                             AS delivered,
  COUNTIF(engaged)                                               AS engaged,
  COUNTIF(clicked)                                               AS clicks,
  ROUND(SUM(cost), 2)                                            AS cost_usd,
  ROUND(SAFE_DIVIDE(COUNTIF(delivered), COUNT(*)), 4)            AS delivery_rate,
  ROUND(SAFE_DIVIDE(COUNTIF(engaged), COUNTIF(delivered)), 4)    AS engagement_rate,
  ROUND(SAFE_DIVIDE(COUNTIF(clicked), COUNTIF(delivered)), 4)    AS ctr,
  ROUND(SAFE_DIVIDE(COUNTIF(clicked), COUNTIF(engaged)), 4)      AS click_to_engage_rate,
  ROUND(SAFE_DIVIDE(SUM(cost), COUNTIF(clicked)), 2)             AS cost_per_click
FROM `telco_campaign.touches`
GROUP BY channel
ORDER BY channel;

-- 2) Targeted vs holdout conversion
CREATE OR REPLACE TABLE `telco_campaign.kpi_crosssell_groups` AS
SELECT
  a.assignment_group,
  COUNT(*)                                               AS customers,
  COUNT(c.customer_id)                                   AS conversions,
  ROUND(SAFE_DIVIDE(COUNT(c.customer_id), COUNT(*)), 4)  AS conversion_rate
FROM `telco_campaign.xs_assignment` AS a
LEFT JOIN `telco_campaign.conversions` AS c USING (customer_id)
GROUP BY a.assignment_group;

-- 3) Customer funnel (targeted group)
CREATE OR REPLACE TABLE `telco_campaign.kpi_customer_funnel` AS
WITH per_customer AS (
  SELECT
    a.customer_id,
    LOGICAL_OR(t.delivered)              AS any_delivered,
    LOGICAL_OR(t.engaged)                AS any_engaged,
    LOGICAL_OR(t.clicked)                AS any_click,
    LOGICAL_OR(c.customer_id IS NOT NULL) AS converted
  FROM `telco_campaign.xs_assignment` AS a
  LEFT JOIN `telco_campaign.touches` AS t USING (customer_id)
  LEFT JOIN `telco_campaign.conversions` AS c USING (customer_id)
  WHERE a.assignment_group = 'targeted'
  GROUP BY a.customer_id
)
SELECT 'targeted' AS stage, COUNT(*) AS customers FROM per_customer
UNION ALL SELECT 'delivered', COUNTIF(any_delivered) FROM per_customer
UNION ALL SELECT 'engaged',   COUNTIF(any_engaged)   FROM per_customer
UNION ALL SELECT 'clicked',   COUNTIF(any_click)     FROM per_customer
UNION ALL SELECT 'converted after a click',   COUNTIF(converted AND any_click) FROM per_customer
UNION ALL SELECT 'converted without a click', COUNTIF(converted AND NOT IFNULL(any_click, FALSE)) FROM per_customer;

-- 4) Retention experiment by segment
CREATE OR REPLACE TABLE `telco_campaign.kpi_retention_by_segment` AS
SELECT
  s.segment,
  r.assignment_group,
  COUNT(*)                                   AS customers,
  SUM(r.churned_90d)                         AS churners,
  ROUND(AVG(r.churned_90d), 4)               AS churn_rate_90d,
  ROUND(SUM(r.discount_cost + r.contact_cost), 2) AS cost_usd,
  ROUND(AVG(sc.clv), 2)                      AS mean_clv
FROM `telco_campaign.retention` AS r
JOIN `telco_campaign.segments` AS s  USING (customer_id)
JOIN `telco_campaign.scores`   AS sc USING (customer_id)
GROUP BY s.segment, r.assignment_group
ORDER BY s.segment, r.assignment_group;

-- 5) Retention uplift by segment with a normal-approximation 95% CI
--    (the Python step uses a bootstrap; the two should agree closely)
CREATE OR REPLACE TABLE `telco_campaign.kpi_retention_uplift` AS
WITH g AS (
  SELECT
    s.segment,
    AVG(IF(r.assignment_group = 'control', r.churned_90d, NULL)) AS p_control,
    AVG(IF(r.assignment_group = 'offer',   r.churned_90d, NULL)) AS p_offer,
    COUNTIF(r.assignment_group = 'control')                      AS n_control,
    COUNTIF(r.assignment_group = 'offer')                        AS n_offer
  FROM `telco_campaign.retention` AS r
  JOIN `telco_campaign.segments` AS s USING (customer_id)
  GROUP BY s.segment
)
SELECT
  segment,
  ROUND(100 * (p_control - p_offer), 2) AS uplift_pp,
  ROUND(100 * (p_control - p_offer - 1.96 * SQRT(p_control * (1 - p_control) / n_control
                                                + p_offer * (1 - p_offer) / n_offer)), 2) AS ci_low_pp,
  ROUND(100 * (p_control - p_offer + 1.96 * SQRT(p_control * (1 - p_control) / n_control
                                                + p_offer * (1 - p_offer) / n_offer)), 2) AS ci_high_pp
FROM g
ORDER BY uplift_pp DESC;
