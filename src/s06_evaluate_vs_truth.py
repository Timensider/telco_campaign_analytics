"""Step 6: compare the analysis with the simulated truth.

This step exists only because the campaign data are simulated. With real data
the truth is unknown, which is exactly why the experiment design matters.
"""
import numpy as np
import pandas as pd

from config import CHANNELS, OUT, PROCESSED, ROOT, TRUTH, RET_DISCOUNT, RET_DISCOUNT_MONTHS, RET_CONTACT_COST

CAMPAIGN = ROOT / "data" / "campaign"


def retention_check(by: str) -> pd.DataFrame:
    est = pd.read_csv(OUT / f"retention_uplift_by_{'segment' if by == 'segment' else 'risk_band'}.csv"
                      ).astype({by: str}).set_index(by)
    obs = pd.read_csv(CAMPAIGN / "retention_experiment.csv")
    tr = pd.read_parquet(TRUTH / "retention_truth.parquet")
    sc = pd.read_parquet(PROCESSED / "scores.parquet")
    cust = pd.read_parquet(PROCESSED / "customers.parquet")[["customer_id", "arpu"]]
    d = obs.merge(tr, on="customer_id").merge(sc, on="customer_id").merge(cust, on="customer_id")
    d["risk_band"] = pd.qcut(d["p_churn"], [0, 0.5, 0.8, 1.0],
                             labels=["1 low (bottom 50%)", "2 medium (next 30%)", "3 high (top 20%)"]).astype(str)
    off = d[d["group"] == "offer"]
    rows = []
    for name, g in list(off.groupby(by)) + [("All customers", off)]:
        # Expected net value of offering this group, under the truth.
        exp_cost = ((1 - g["q1"]) * RET_DISCOUNT * g["arpu"] * RET_DISCOUNT_MONTHS + RET_CONTACT_COST).sum()
        exp_value = (g["tau"] * g["clv_truth"]).sum()
        e = est.loc[name]
        true_pp = 100 * g["tau"].mean()
        rows.append({by: name, "true_uplift_pp": true_pp, "estimated_uplift_pp": e["uplift_pp"],
                     "ci_low_pp": e["uplift_ci_low_pp"], "ci_high_pp": e["uplift_ci_high_pp"],
                     "ci_covers_truth": e["uplift_ci_low_pp"] <= true_pp <= e["uplift_ci_high_pp"],
                     "true_net_value_usd": exp_value - exp_cost, "estimated_net_value_usd": e["net_value_usd"],
                     "net_ci_low_usd": e["net_ci_low_usd"], "net_ci_high_usd": e["net_ci_high_usd"],
                     "net_ci_covers_truth": e["net_ci_low_usd"] <= exp_value - exp_cost <= e["net_ci_high_usd"],
                     "recommendation": e["recommendation"]})
    return pd.DataFrame(rows)


def attribution_check():
    att = pd.read_csv(OUT / "attribution_by_method.csv", index_col="channel").loc[CHANNELS]
    truth = pd.read_csv(TRUTH / "crosssell_channel_truth.csv").set_index("channel")
    shares = att / att.sum()
    shares["truth"] = truth["true_share"]
    err = (shares.drop(columns="truth").sub(shares["truth"], axis=0).abs().mean() * 100).rename("mean_abs_error_pp")
    rank_ok = shares.drop(columns="truth").apply(
        lambda s: s.rank().astype(int).tolist() == shares["truth"].rank().astype(int).tolist())
    summary = pd.DataFrame({"mean_abs_error_pp": err, "channel_ranking_correct": rank_ok})

    lift = pd.read_csv(OUT / "crosssell_holdout_lift.csv").iloc[0]
    t = truth.iloc[0]
    inc = pd.DataFrame([{
        "true_incremental_conversions": t["true_incremental_total"],
        "holdout_estimate": lift["incremental_conversions"],
        "holdout_ci_low": lift["incremental_ci_low"], "holdout_ci_high": lift["incremental_ci_high"],
        "ci_covers_truth": lift["incremental_ci_low"] <= t["true_incremental_total"] <= lift["incremental_ci_high"],
        "conversions_credited_by_any_attribution_method": lift["conversions_credited_by_attribution"],
        "expected_organic_conversions_in_targeted_group": t["expected_conversions_no_campaign"],
    }])
    return shares, summary, inc


def main():
    ret = retention_check("segment")
    ret_risk = retention_check("risk_band")
    shares, summary, inc = attribution_check()
    ret.round(3).to_csv(OUT / "eval_retention_vs_truth.csv", index=False)
    ret_risk.round(3).to_csv(OUT / "eval_retention_risk_band_vs_truth.csv", index=False)
    shares.round(3).to_csv(OUT / "eval_attribution_shares_vs_truth.csv")
    summary.round(2).to_csv(OUT / "eval_attribution_error.csv")
    inc.round(1).to_csv(OUT / "eval_incrementality_vs_truth.csv", index=False)
    pd.set_option("display.width", 200)
    cols = ["true_uplift_pp", "estimated_uplift_pp", "ci_covers_truth",
            "true_net_value_usd", "estimated_net_value_usd", "net_ci_covers_truth"]
    print("s06: retention vs truth\n", ret[["segment"] + cols].round(1).to_string())
    print(ret_risk[["risk_band"] + cols].round(1).to_string())
    print("    attribution shares vs truth\n", shares.round(3).to_string())
    print(summary.round(2).to_string())
    print(inc.round(1).T.to_string())


if __name__ == "__main__":
    main()
