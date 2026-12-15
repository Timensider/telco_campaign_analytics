# Telco customer and campaign analytics

**Eszter Varga – Data Scientist**  
GitHub: [@Timensider](https://github.com/Timensider)

This project looks at the customers of a telecom company and asks practical questions a marketing team would ask: who is likely to leave, who is worth the most, whether a discount to keep customers pays off, and which marketing channels really bring in sales.

**The data.** The customers are real: IBM's public Telco Customer Churn sample, 7,043 customers of a fictional US operator. The two marketing campaigns are simulated on top of these customers. I simulated them on purpose: when I set the true effect of each offer and channel myself, I can check whether the analysis finds it. With real campaign data nobody knows the right answer, so a method can look convincing and still be wrong.

## In short

- **One in four customers left** (26.5%). Contract type matters most: 42.7% of customers on monthly contracts left, against 2.8% on two-year contracts. New customers leave most often (52.9% in their first six months), and fibre customers leave more than DSL customers on every contract type.
- **A few customers hold most of the value.** The group I call *Loyal bundlers* is a quarter of the customers but half of the total customer value. Another group, *Fiber, early tenure*, pays almost as much each month, but its customers leave so often that each is worth 3.5 times less on average.
- **The discount to keep customers worked, but lost money.** It reduced leaving by 3.6 percentage points, yet the discounts cost about 37,800 USD more than the customers they kept were worth. For the half of customers least likely to leave, it changed nothing and cost about 45,000 USD.
- **The add-on campaign paid off.** 11.4% of customers who got the messages bought the add-on, against 3.2% of a group that got nothing. That is about 202 extra sales, and each one cost about 11 USD.
- **The usual ways of giving credit to channels were unreliable.** None of the five common methods ranked the four channels (email, SMS, app push, paid social) in the right order. Only the group that got no messages showed what the campaign really added.

![Customers vs value by segment](outputs/charts/segments_customers_vs_value.png)

![Effect of the discount by churn risk and segment](outputs/charts/retention_uplift.png)

![Channel credit by method compared with the true share](outputs/charts/attribution_vs_truth.png)

## What a marketing team could do

1. **Offer the discount only to customers likely to leave.** Stop it for the low-risk half and for the *Loyal bundlers*, and test a cheaper offer on the riskiest fifth.
2. **Don't use discounts on the most valuable group.** *Loyal bundlers* rarely leave; a discount mostly gives money away.
3. **Focus on new fibre customers.** They are the largest group and leave most, mostly in the first months of their contract.
4. **Keep a group that gets no messages in every campaign.** It is the only reliable way to see what a campaign adds. Use channel credit methods for a rough picture only, and test a channel with its own no-message group before moving budget.

## Words used in this project

| Word | What it means here |
|---|---|
| **Churn** | A customer leaving. The churn rate is the share of customers who left. |
| **Tenure** | How many months a customer has been with the company (0 to 72 in this data). |
| **ARPU** | Average revenue per user: what a customer pays per month. |
| **Margin** | The part of the price the company keeps after the direct costs of the service. I assumed 60%. |
| **CLV** | Customer lifetime value: the margin a customer is expected to bring over the next three years, taking into account how likely they are to leave. |
| **Segment** | A group of similar customers, found by k-means clustering. Churn was not used to build the groups. |
| **Control group / holdout group** | Customers picked at random who did not get the offer or the messages. They show what would have happened anyway. "Holdout" is the usual marketing word, "control group" the usual research word. |
| **Uplift** | How much the offer changed behaviour: churn in the control group minus churn in the group that got the offer. |
| **Incremental sales** | Sales that happened because of the campaign, not the ones that would have happened anyway. |
| **Attribution** | Methods that split the credit for each sale among the channels the customer saw, for example "all credit to the last message clicked". |
| **Confidence interval** | A range that should contain the true value 95% of the time. A wide range means an uncertain result. |
| **AUC** | How well a model ranks customers. 0.5 is a coin toss, 1 is perfect; the churn model reaches 0.84. |
| **Robustness** | Whether the conclusions still hold when the random draws or the assumptions change. |

## How it was done

![Notebook workflow](docs/notebook_workflow.png)

The work runs in seven notebooks, opened in order. Each one runs a step of the analysis, shows the results and ends with findings.

| Notebook | Question | Methods |
|---|---|---|
| `01_data_quality_and_eda` | What needs cleaning, and what goes together with churn? | data-quality checks, crosstabs, charts |
| `02_segmentation` | Which groups of customers are there? | k-means clustering, silhouette score, stability check |
| `03_churn_clv` | Who is likely to leave, and where is the value? | logistic regression vs gradient boosting, cross-validation, CLV |
| `04_retention` | Did the discount work and pay off, and for whom? | randomised experiment, uplift, bootstrap confidence intervals |
| `05_crosssell` | Which channels worked, and can channel credit be trusted? | funnel KPIs, no-message (holdout) group, five attribution methods |
| `06_summary` | The whole project in one place | |
| `07_robustness` | Do the conclusions hold? | 20 repeated simulations, different margin assumptions |

**How the files fit together.** The work itself is done by Python scripts in `src/`, one per step. The notebooks run these scripts and show their results. All settings and assumptions (file locations, margin, campaign costs) are in one file, `src/config.py`, so changing one number there updates every result. One command, `python run_all.py`, rebuilds everything from the raw data.

## Checking the results

Because the campaigns are simulated, every estimate could be compared with the true value:

- All 18 confidence intervals for the discount campaign contained the true value.
- The estimate of extra sales from the add-on campaign (202) was close to the truth (218).
- The check also caught a mistake in an early version: valuing every kept customer at the average customer value overstated the benefit, because the discount mainly keeps high-risk customers, who are worth less. The analysis now weights customer value by churn risk.

I then repeated the simulation 20 more times with different random draws, and tried margins of 40% and 80% instead of 60%:

- 348 of 360 intervals (96.7%) contained the true value, close to the 95% expected.
- The low-risk half was rated "stop the offer" in 19 of 20 runs.
- No channel credit method got the channel order right more than 3 times out of 20.
- The margin changed the amounts, but not the recommendations.

## BigQuery

The KPI calculations also exist in Google BigQuery's SQL (`sql/bigquery/campaign_kpis.sql`). I ran them in the free BigQuery sandbox, and the results matched the local pipeline.

![KPI results in BigQuery](docs/big_query_result_01.png)

![Checking the BigQuery results against the local pipeline](docs/big_query_result_02.png)

## Run it

```bash
pip install -r requirements.txt
python run_all.py
```

The data is downloaded automatically the first time. The robustness check is slower and runs separately: `python src/s08_robustness.py`.

To follow the analysis step by step, open the notebooks in `notebooks/` with JupyterLab and run them in order, from 1 to 7.

## Limitations

- **The campaigns are simulated.** The results show what the methods can and cannot find under my assumptions. They say nothing about how real customers would respond.
- **Churn comes from one point in time.** The customer details and the churn flag were recorded together, so the model recognises who left rather than predicting who will leave next.
- **The money figures rest on assumptions:** a 60% margin, a three-year horizon for customer value, and my estimates of campaign costs. They change the amounts more than the comparisons.
- **Amounts are in US dollars,** as in the IBM data.

## Tools

Python (pandas, scikit-learn, matplotlib), SQL (DuckDB, BigQuery), Git. Result tables are also saved as CSV files ready for Power BI.

## How this project was made

I built this project with the help of an AI assistant (Claude, by Anthropic).

## Data source

IBM Telco Customer Churn, from the [IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) repository (Apache-2.0 licence). The file is downloaded when the project runs and is not stored in this repository.
