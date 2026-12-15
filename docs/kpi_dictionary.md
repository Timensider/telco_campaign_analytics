# KPI dictionary

Every KPI in the project, with its formula and the table it comes from. Money is in USD, because the IBM dataset bills in dollars.

## Customer and value

| KPI | Definition | Formula | Source |
|---|---|---|---|
| ARPU | Average revenue per user, per month | mean of `MonthlyCharges` | `kpi_segment_summary` |
| Churn rate | Share of customers who left in the observed month (IBM flag) | churned / customers | `kpi_segment_summary` |
| Churn probability | Out-of-fold probability from the logistic churn model | model output | `scores.parquet` |
| Monthly hazard | Churn probability scaled to a realistic monthly rate | 0.25 × churn probability | `scores.parquet` |
| CLV | Customer lifetime value: discounted margin over the next 36 months | Σ ARPU × 60% × (1 − hazard)^t / 1.01^t, t = 1…36 | `clv_by_segment.csv` |
| CLV of a saved customer | CLV weighted by churn risk, because an offer mainly saves high-risk customers | Σ(p × CLV) / Σ p over offered customers | `retention_uplift_by_*.csv` |

## Retention experiment

| KPI | Definition | Formula | Source |
|---|---|---|---|
| 90-day churn rate | Share of a group that left within 90 days | churners / customers | `kpi_retention_by_segment` |
| Uplift | Churn reduction caused by the offer | control churn − offer churn, in percentage points | `retention_uplift_by_*.csv` |
| Customers saved | Customers kept because of the offer | uplift × customers offered | same |
| Offer cost | Discount paid to offered customers who stayed, plus contact cost | 15% × ARPU × 3 months + $0.50 | same |
| Net value | Value of saved customers minus offer cost | saved × CLV of a saved customer − cost | same |
| ROI | Net value per dollar spent | net value / cost | same |

## Cross-sell campaign

| KPI | Definition | Formula | Source |
|---|---|---|---|
| Delivery rate | Touches that reached the customer | delivered / sent | `kpi_channel_funnel` |
| Engagement rate | Delivered touches that were opened (email), read (SMS), seen (push) or viewed (social) | engaged / delivered | same |
| CTR | Click-through rate | clicks / delivered | same |
| Click-to-engage rate | Clicks among engaged touches | clicks / engaged | same |
| Cost per click | Sending or media cost per click (fixed costs excluded) | media cost / clicks | same |
| Conversion rate | Customers who bought the add-on within 28 days | conversions / customers | `kpi_crosssell_groups` |
| Incremental conversions | Conversions caused by the campaign, read from the holdout | targeted × (targeted rate − holdout rate) | `crosssell_holdout_lift.csv` |
| Incremental CPA | Full campaign cost per incremental conversion | (media + fixed cost) / incremental conversions | same |
| Attributed CPA | Channel cost per conversion credited by an attribution method | channel cost / credited conversions | `cpa_by_method.csv` |
| Campaign ROI | Margin from incremental add-ons minus cost, per dollar | (incremental × $10 × 12 × 60% − cost) / cost | `crosssell_holdout_lift.csv` |

## Attribution methods

| Method | Who gets the credit for a conversion |
|---|---|
| Last click | The channel of the last click. Conversions without a click stay unattributed. |
| Last touch | The last engaged touch (open, read, view or click). |
| First touch | The first engaged touch. |
| Linear | Every engaged touch gets an equal share. |
| Markov | Removal effect: how much the conversion probability of all paths falls if a channel is taken out of a first-order Markov chain. |

All five methods credit every conversion of a customer who had a touch, including conversions that would have happened anyway. Only the holdout gives the incremental number.
