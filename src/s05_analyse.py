"""Step 5: analyse the campaigns as an analyst would, from the observed tables only.

- KPIs in SQL (DuckDB warehouse)
- Retention experiment: uplift by segment with bootstrap intervals, ROI, targeting
- Cross-sell: holdout lift and five attribution methods, CPA per channel
"""
import duckdb
import numpy as np
import pandas as pd

from config import (CHANNELS, GROSS_MARGIN, OUT, POWERBI, PROCESSED, ROOT, SEED, SQL, WAREHOUSE,
                    XS_ADDON_MONTHS_VALUED, XS_ADDON_PRICE, XS_FIXED_COST)

CAMPAIGN = ROOT / "data" / "campaign"
N_BOOT = 1000


# ---------------------------------------------------------------- warehouse
def load_warehouse() -> duckdb.DuckDBPyConnection:
    WAREHOUSE.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(WAREHOUSE))
    tables = {
        "customers": PROCESSED / "customers.parquet",
        "segments": PROCESSED / "segments.parquet",
        "scores": PROCESSED / "scores.parquet",
        "retention": CAMPAIGN / "retention_experiment.csv",
        "touches": CAMPAIGN / "crosssell_touches.csv",
        "conversions": CAMPAIGN / "crosssell_conversions.csv",
        "xs_assignment": CAMPAIGN / "crosssell_assignment.csv",
    }
    for name, path in tables.items():
        reader = "read_parquet" if path.suffix == ".parquet" else "read_csv_auto"
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {reader}('{path.as_posix()}')")
    con.execute((SQL / "duckdb" / "campaign_kpis.sql").read_text())
    return con


# ---------------------------------------------------------------- retention
def uplift_table(df: pd.DataFrame, by: str, rng) -> pd.DataFrame:
    """Churn uplift, value and verdict for each level of `by` plus the total."""
    rows = []
    for key, g in list(df.groupby(by, observed=True)) + [("All customers", df)]:
        t = g.loc[g["group"] == "offer", "churned_90d"].to_numpy()
        c = g.loc[g["group"] == "control", "churned_90d"].to_numpy()
        uplift = c.mean() - t.mean()          # churn reduction (share of customers)
        boot = np.array([rng.choice(c, len(c)).mean() - rng.choice(t, len(t)).mean()
                         for _ in range(N_BOOT)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        treated = g[g["group"] == "offer"]
        n = len(treated)
        # The customers an offer saves are mostly the high-risk ones, whose CLV is
        # below the group average, so CLV is weighted by predicted churn risk.
        clv_saved = np.average(treated["clv"], weights=treated["p_churn"])
        cost = (treated["discount_cost"] + treated["contact_cost"]).sum()
        net = uplift * n * clv_saved - cost
        rows.append({by: key, "offered": n, "control": len(c),
                     "churn_offer": t.mean(), "churn_control": c.mean(),
                     "uplift_pp": 100 * uplift, "uplift_ci_low_pp": 100 * lo, "uplift_ci_high_pp": 100 * hi,
                     "customers_saved": uplift * n, "clv_avg_usd": treated["clv"].mean(),
                     "clv_saved_customer_usd": clv_saved, "cost_usd": cost,
                     "naive_net_value_usd": uplift * n * treated["clv"].mean() - cost,
                     "net_value_usd": net,
                     "net_ci_low_usd": lo * n * clv_saved - cost,
                     "net_ci_high_usd": hi * n * clv_saved - cost,
                     "roi": net / cost if cost else np.nan})
    out = pd.DataFrame(rows)

    def verdict(r):
        if r[by] == "All customers":
            return ""
        if r["uplift_ci_high_pp"] < 0:
            return "Exclude: the offer raises churn"
        if r["net_ci_low_usd"] > 0:
            return "Target: pays back even at the low end of the effect"
        if r["net_ci_high_usd"] < 0:
            return ("Exclude: works, but the discount costs more than it saves"
                    if r["uplift_ci_low_pp"] > 0 else
                    "Exclude: no clear effect, and the discount costs more than it saves")
        return "Borderline: pays back only if the effect is at the upper end; test a cheaper offer"
    out["recommendation"] = out.apply(verdict, axis=1)
    return out


def retention_analysis(con):
    df = con.execute("""
        SELECT r.customer_id, r."group", r.churned_90d, r.discount_cost, r.contact_cost,
               s.segment, sc.clv, sc.p_churn
        FROM retention r JOIN segments s USING (customer_id) JOIN scores sc USING (customer_id)
    """).df()
    # Risk bands from the churn model, cut on the whole active base.
    df["risk_band"] = pd.qcut(df["p_churn"], [0, 0.5, 0.8, 1.0],
                              labels=["1 low (bottom 50%)", "2 medium (next 30%)", "3 high (top 20%)"])
    rng = np.random.default_rng(SEED)
    return uplift_table(df, "segment", rng), uplift_table(df, "risk_band", rng)


# ---------------------------------------------------------------- attribution
def paths(con) -> pd.DataFrame:
    """One row per targeted customer: ordered engaged touches, clicks, conversion flag."""
    t = con.execute("""
        SELECT t.customer_id, t.channel, t.day, t.engaged, t.clicked
        FROM touches t JOIN xs_assignment a USING (customer_id)
        WHERE a."group" = 'targeted' AND t.engaged
        ORDER BY t.customer_id, t.day, t.channel
    """).df()
    conv = set(con.execute("SELECT customer_id FROM conversions").df()["customer_id"])
    targ = con.execute("""SELECT customer_id FROM xs_assignment WHERE "group"='targeted'""").df()
    g = t.groupby("customer_id")
    p = pd.DataFrame({
        "path": g["channel"].apply(list),
        "clicks": g.apply(lambda x: list(x.loc[x["clicked"], "channel"]), include_groups=False),
    })
    p = targ.set_index("customer_id").join(p)
    p["path"] = p["path"].apply(lambda v: v if isinstance(v, list) else [])
    p["clicks"] = p["clicks"].apply(lambda v: v if isinstance(v, list) else [])
    p["converted"] = p.index.isin(conv)
    return p


def rule_based(p: pd.DataFrame) -> pd.DataFrame:
    conv = p[p["converted"]]
    credit = {m: dict.fromkeys(CHANNELS, 0.0) for m in ["last_click", "last_touch", "first_touch", "linear"]}
    unattributed = dict.fromkeys(credit, 0)
    for path, clicks in zip(conv["path"], conv["clicks"]):
        if clicks:
            credit["last_click"][clicks[-1]] += 1
        else:
            unattributed["last_click"] += 1
        if path:
            credit["last_touch"][path[-1]] += 1
            credit["first_touch"][path[0]] += 1
            for ch in path:
                credit["linear"][ch] += 1 / len(path)
        else:
            for m in ["last_touch", "first_touch", "linear"]:
                unattributed[m] += 1
    df = pd.DataFrame(credit)
    df.loc["(no touch / organic)"] = pd.Series(unattributed)
    return df


def markov(p: pd.DataFrame) -> pd.Series:
    """First-order Markov removal effect, scaled to the converted total."""
    states = ["start"] + CHANNELS + ["conv", "null"]
    idx = {s: i for i, s in enumerate(states)}

    def collapse(path):
        out = []
        for ch in path:
            if not out or out[-1] != ch:
                out.append(ch)
        return out

    counts = np.zeros((len(states), len(states)))
    for path, c in zip(p["path"], p["converted"]):
        seq = ["start"] + collapse(path) + ["conv" if c else "null"]
        for a, b in zip(seq[:-1], seq[1:]):
            counts[idx[a], idx[b]] += 1

    def p_conv(removed=None):
        P = counts.copy()
        if removed is not None:
            r = idx[removed]
            P[:, idx["null"]] += P[:, r]   # anything that would go to the removed channel is lost
            P[:, r] = 0
            P[r, :] = 0
        rows = P.sum(axis=1, keepdims=True)
        P = np.divide(P, rows, out=np.zeros_like(P), where=rows > 0)
        trans = [idx["start"]] + [idx[c] for c in CHANNELS]
        Q = P[np.ix_(trans, trans)]
        R = P[np.ix_(trans, [idx["conv"]])]
        absorb = np.linalg.solve(np.eye(len(trans)) - Q, R)
        return absorb[0, 0]

    base = p_conv()
    rem = pd.Series({ch: (base - p_conv(ch)) / base for ch in CHANNELS})
    total_conv_with_touch = p.loc[p["converted"] & p["path"].str.len().gt(0)].shape[0]
    return rem / rem.sum() * total_conv_with_touch


def crosssell_analysis(con):
    p = paths(con)
    att = rule_based(p)
    att["markov"] = pd.concat([markov(p), pd.Series({"(no touch / organic)": float(
        (p["converted"] & p["path"].str.len().eq(0)).sum())})])
    att.index.name = "channel"

    funnel = con.execute("SELECT * FROM kpi_channel_funnel").df().set_index("channel")
    # Full channel cost = media/sending cost from the log + fixed set-up and creative cost.
    funnel["total_cost_usd"] = funnel["cost_usd"] + pd.Series(XS_FIXED_COST)
    cpa = pd.DataFrame({m: funnel["total_cost_usd"] / att.loc[CHANNELS, m].replace(0, np.nan)
                        for m in att.columns}).round(2)
    cpa.index.name = "channel"

    groups = con.execute("SELECT * FROM kpi_crosssell_groups").df().set_index("group")
    rt, rh = groups.loc["targeted", "conversion_rate"], groups.loc["holdout", "conversion_rate"]
    nt, nh = groups.loc["targeted", "customers"], groups.loc["holdout", "customers"]
    rng = np.random.default_rng(SEED)
    yt = np.r_[np.ones(groups.loc["targeted", "conversions"]), np.zeros(nt - groups.loc["targeted", "conversions"])]
    yh = np.r_[np.ones(groups.loc["holdout", "conversions"]), np.zeros(nh - groups.loc["holdout", "conversions"])]
    boot = [nt * (rng.choice(yt, nt).mean() - rng.choice(yh, nh).mean()) for _ in range(N_BOOT)]
    total_cost = funnel["total_cost_usd"].sum()
    inc = nt * (rt - rh)
    margin_per_conv = XS_ADDON_PRICE * XS_ADDON_MONTHS_VALUED * GROSS_MARGIN
    lift = pd.DataFrame([{
        "targeted_conversion_rate": rt, "holdout_conversion_rate": rh,
        "incremental_conversions": inc,
        "incremental_ci_low": np.percentile(boot, 2.5), "incremental_ci_high": np.percentile(boot, 97.5),
        "conversions_credited_by_attribution": int(groups.loc["targeted", "conversions"]),
        "campaign_cost_usd": total_cost,
        "incremental_cpa_usd": total_cost / inc if inc > 0 else np.nan,
        "incremental_margin_usd": inc * margin_per_conv,
        "roi": (inc * margin_per_conv - total_cost) / total_cost,
    }])
    return att, cpa, lift, p


def export_for_bigquery(con) -> None:
    """CSV files ready to upload to BigQuery (see docs/bigquery_steps.md).

    `group` is a reserved word in BigQuery, so the column becomes assignment_group,
    and booleans are written as lowercase true/false.
    """
    dest = ROOT / "data" / "bigquery_upload"
    dest.mkdir(parents=True, exist_ok=True)
    for t in ["touches", "conversions", "xs_assignment", "retention", "segments", "scores"]:
        df = con.execute(f"SELECT * FROM {t}").df()
        df = df.rename(columns={"group": "assignment_group"})
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].map({True: "true", False: "false"})
        df.to_csv(dest / f"{t}.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    POWERBI.mkdir(parents=True, exist_ok=True)
    con = load_warehouse()

    ret, ret_risk = retention_analysis(con)
    ret.round(4).to_csv(OUT / "retention_uplift_by_segment.csv", index=False)
    ret_risk.round(4).to_csv(OUT / "retention_uplift_by_risk_band.csv", index=False)
    att, cpa, lift, _ = crosssell_analysis(con)
    att.round(2).to_csv(OUT / "attribution_by_method.csv")
    cpa.to_csv(OUT / "cpa_by_method.csv")
    lift.round(4).to_csv(OUT / "crosssell_holdout_lift.csv", index=False)

    # Power BI exports (flat CSVs)
    for t in ["kpi_channel_funnel", "kpi_crosssell_groups", "kpi_customer_funnel",
              "kpi_retention_by_segment", "kpi_segment_summary"]:
        con.execute(f"SELECT * FROM {t}").df().to_csv(POWERBI / f"{t}.csv", index=False)
    att.reset_index().melt(id_vars="channel", var_name="method", value_name="credited_conversions") \
       .round(2).to_csv(POWERBI / "attribution_long.csv", index=False)
    ret.round(4).to_csv(POWERBI / "retention_uplift_by_segment.csv", index=False)
    export_for_bigquery(con)
    ret_risk.round(4).to_csv(POWERBI / "retention_uplift_by_risk_band.csv", index=False)
    con.close()

    pd.set_option("display.width", 200)
    cols = ["uplift_pp", "uplift_ci_low_pp", "uplift_ci_high_pp", "net_value_usd",
            "net_ci_low_usd", "net_ci_high_usd", "recommendation"]
    print("s05: retention\n", ret[["segment"] + cols].round(1).to_string())
    print(ret_risk[["risk_band"] + cols].round(1).to_string())
    print("    attribution\n", att.round(1).to_string())
    print("    holdout lift\n", lift.round(3).T.to_string())


if __name__ == "__main__":
    main()
