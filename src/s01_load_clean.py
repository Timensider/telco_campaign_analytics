"""Step 1: load the IBM Telco Customer Churn file, clean it and log every fix."""
import pandas as pd

from config import PROCESSED, RAW_FILE, SOURCE_URL

ADDON_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
              "TechSupport", "StreamingTV", "StreamingMovies"]


def main() -> pd.DataFrame:
    if not RAW_FILE.exists():
        raise SystemExit(f"Missing {RAW_FILE}. Run scripts/download_data.py or get it from {SOURCE_URL}")
    df = pd.read_csv(RAW_FILE)
    dq = []

    n = len(df)
    dq.append(("rows_loaded", n, "7,043 customers expected"))
    dup = df["customerID"].duplicated().sum()
    dq.append(("duplicate_customer_ids", int(dup), "must be 0"))
    assert dup == 0

    # TotalCharges is text and blank for customers in their first month.
    blank = df["TotalCharges"].astype(str).str.strip().eq("")
    dq.append(("blank_total_charges", int(blank.sum()),
               "all have tenure 0; set to 0 because nothing has been billed yet"))
    assert (df.loc[blank, "tenure"] == 0).all()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].where(~blank, "0"))

    # "No internet service" / "No phone service" mean the same as "No" for analysis,
    # but keep the information in has_internet / has_phone.
    df["has_phone"] = (df["PhoneService"] == "Yes").astype(int)
    df["has_internet"] = (df["InternetService"] != "No").astype(int)
    for c in ADDON_COLS + ["MultipleLines"]:
        df[c] = (df[c] == "Yes").astype(int)
    for c in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[c] = (df[c] == "Yes").astype(int)
    df["churned"] = (df["Churn"] == "Yes").astype(int)
    df = df.drop(columns=["Churn"])

    df["n_addons"] = df[ADDON_COLS].sum(axis=1)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["arpu"] = df["MonthlyCharges"]
    # Billing consistency: TotalCharges should be close to tenure x MonthlyCharges.
    ratio = df["TotalCharges"] / (df["tenure"] * df["MonthlyCharges"]).replace(0, pd.NA)
    off = ((ratio < 0.8) | (ratio > 1.2)).sum()
    dq.append(("billing_ratio_outside_0.8_1.2", int(off),
               "price changes over time; informational only"))

    df = df.rename(columns={"customerID": "customer_id", "SeniorCitizen": "senior",
                            "MonthlyCharges": "monthly_charges", "TotalCharges": "total_charges"})
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "customers.parquet", index=False)
    pd.DataFrame(dq, columns=["check", "value", "note"]).to_csv(PROCESSED / "dq_log.csv", index=False)
    print(f"s01: {n} customers, churn rate {df.churned.mean():.1%}")
    return df


if __name__ == "__main__":
    main()
