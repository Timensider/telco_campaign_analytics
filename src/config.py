"""Shared paths and assumptions for the telco customer and campaign project.

Everything marked ASSUMPTION is a simulation or business parameter chosen for
this practice project. It is not taken from the IBM dataset or from any real
operator.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TRUTH = ROOT / "data" / "truth"          # simulated ground truth, never used by the analysis
WAREHOUSE = ROOT / "data" / "warehouse" / "telco.duckdb"
OUT = ROOT / "outputs"
POWERBI = OUT / "powerbi"
CHARTS = OUT / "charts"
SQL = ROOT / "sql"

RAW_FILE = RAW / "Telco-Customer-Churn.csv"
SOURCE_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
              "master/data/Telco-Customer-Churn.csv")

SEED = 42

# --- Customer value (ASSUMPTIONS) ------------------------------------------
GROSS_MARGIN = 0.60          # share of monthly revenue kept as margin
CLV_HORIZON_MONTHS = 36      # CLV is capped at three years
MONTHLY_DISCOUNT_RATE = 0.01 # roughly 12.7% a year
# The IBM "Churn" flag marks customers who left "within the last month".
# A 26.5% monthly churn rate is unrealistic for a real operator, so the model's
# probability is scaled down to get a plausible monthly hazard.
HAZARD_SCALE = 0.25

# --- Retention experiment (ASSUMPTIONS) ------------------------------------
RET_CONTROL_SHARE = 0.30     # random holdout that gets no offer
RET_DISCOUNT = 0.15          # 15% off the monthly bill ...
RET_DISCOUNT_MONTHS = 3      # ... for three months, paid only by customers who stay
RET_CONTACT_COST = 0.50      # USD per contacted customer
RET_WINDOW_MONTHS = 3        # churn is measured over 90 days

# --- Cross-sell campaign (ASSUMPTIONS) -------------------------------------
XS_HOLDOUT_SHARE = 0.10      # eligible customers who receive no touches
XS_ADDON_PRICE = 10.0        # USD per month for the "Secure+Support" add-on
XS_ADDON_MONTHS_VALUED = 12  # revenue counted for the first year only
XS_DAYS = 28
CHANNELS = ["email", "sms", "app_push", "paid_social"]
CHANNEL_COST = {             # USD per delivered touch (paid social: per impression)
    "email": 0.01,
    "sms": 0.05,
    "app_push": 0.002,
    "paid_social": 0.012,
}
XS_FIXED_COST = {            # USD per channel: creative, set-up, platform fees
    "email": 400.0,
    "sms": 300.0,
    "app_push": 300.0,
    "paid_social": 900.0,
}
