# Data dictionary

The raw file is `data/raw/Telco-Customer-Churn.csv` (IBM Telco Customer Churn): 7,043 rows, one per customer, and 21 columns. IBM does not ship a column dictionary with the file. The descriptions below are written from the values in the data. Where the meaning is an interpretation, the Notes column says so.

## Raw columns

| Column | Type in file | Values | Meaning | Notes |
|---|---|---|---|---|
| `customerID` | text | 7,043 unique IDs | Customer identifier | No duplicates |
| `gender` | text | Female, Male | Customer's gender | Not used in the models |
| `SeniorCitizen` | number | 0, 1 | 1 = senior citizen | The only yes/no column stored as 0/1 instead of Yes/No |
| `Partner` | text | Yes, No | Has a partner | |
| `Dependents` | text | Yes, No | Has dependants (e.g. children) | |
| `tenure` | number | 0–72 | Months with the company | 0 = first month; 72 looks like a cap |
| `PhoneService` | text | Yes, No | Has a phone line | |
| `MultipleLines` | text | Yes, No, No phone service | Has more than one phone line | "No phone service" = no phone line at all |
| `InternetService` | text | DSL, Fiber optic, No | Type of internet connection | "No" = phone-only customer |
| `OnlineSecurity` | text | Yes, No, No internet service | Online security add-on | Six add-on columns share the same three values |
| `OnlineBackup` | text | Yes, No, No internet service | Online backup add-on | |
| `DeviceProtection` | text | Yes, No, No internet service | Device protection add-on | |
| `TechSupport` | text | Yes, No, No internet service | Tech support add-on | |
| `StreamingTV` | text | Yes, No, No internet service | TV streaming add-on | |
| `StreamingMovies` | text | Yes, No, No internet service | Movie streaming add-on | |
| `Contract` | text | Month-to-month, One year, Two year | Contract length | Strongest churn signal |
| `PaperlessBilling` | text | Yes, No | Receives bills electronically | |
| `PaymentMethod` | text | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | How the customer pays | "Automatic" = direct debit or card |
| `MonthlyCharges` | number | 18.25–118.75 | Current monthly bill, USD | Used as ARPU in the project |
| `TotalCharges` | **text** | 6,531 distinct values | Total billed so far, USD | Stored as text; 11 values are a single space (all `tenure` = 0). Converted to a number in `s01` |
| `Churn` | text | Yes, No | Customer left | IBM describes it as left within the last month; see the CLV note in `docs/method_note.md` |

## Columns added in step 1 (`s01_load_clean.py`)

| Column | Meaning |
|---|---|
| `has_phone` | 1 if the customer has a phone line |
| `has_internet` | 1 if the customer has internet (DSL or fibre) |
| `n_addons` | Number of the six add-ons the customer has (0–6) |
| `auto_pay` | 1 if paying by automatic bank transfer or credit card |
| `arpu` | Same as `MonthlyCharges`, under the name used in the KPIs |
| `churned` | 1 if `Churn` = Yes |

In step 1, all Yes/No columns are recoded to 1/0. In the six add-on columns and `MultipleLines`, "No internet service" and "No phone service" become 0; that information is kept in `has_internet` and `has_phone`. Some columns are also renamed: `customer_id`, `senior`, `monthly_charges`, `total_charges`.

## Columns added later

| Column | Added in | Meaning |
|---|---|---|
| `segment` | `s02_segments.py` | Customer segment from k-means (four names) |
| `p_churn` | `s03_churn_clv.py` | Out-of-fold churn probability from the logistic model |
| `hazard_month` | `s03_churn_clv.py` | `p_churn` × 0.25, the assumed monthly churn hazard |
| `clv` | `s03_churn_clv.py` | Customer lifetime value, USD (see `docs/kpi_dictionary.md`) |
