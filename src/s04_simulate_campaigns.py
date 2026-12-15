"""Step 4: simulate two campaigns on the real IBM customer base.

A) Retention offer, run as a randomised experiment (30% holdout).
B) Multichannel cross-sell of a "Secure+Support" add-on (email, SMS, app push,
   paid social) with a 10% no-contact holdout.

The customers and their attributes are real IBM data. The campaign responses are
simulated, so the true effect of every channel and offer is known and the
analysis in step 5 can be checked against it. Files in data/truth/ hold that
truth; the analysis never reads them, only the evaluation step does.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from config import (CHANNEL_COST, CHANNELS, HAZARD_SCALE, PROCESSED, RET_CONTACT_COST,
                    RET_CONTROL_SHARE, RET_DISCOUNT, RET_DISCOUNT_MONTHS, RET_WINDOW_MONTHS,
                    ROOT, SEED, TRUTH, XS_DAYS, XS_HOLDOUT_SHARE)
from s03_churn_clv import CAT, NUM, logit_pipe, clv

CAMPAIGN = ROOT / "data" / "campaign"

# ---- Cross-sell response model (ASSUMPTIONS, the "truth") --------------------
SCHEDULE = {"email": [1, 8, 15], "sms": [4, 18], "app_push": [3, 10, 17, 24]}
SOCIAL_DAILY_IMPRESSION_P = 0.25
P_DELIVER = {"email": 0.97, "sms": 0.98, "app_push": 0.90, "paid_social": 1.00}
P_ENGAGE = {"email": 0.22, "sms": 0.85, "app_push": 0.45, "paid_social": 0.55}  # open/read/seen/viewed
P_CLICK = {"email": 0.12, "sms": 0.04, "app_push": 0.07, "paid_social": 0.010}   # given engaged
BETA_CLICK = {"email": 2.7, "sms": 2.4, "app_push": 2.2, "paid_social": 2.0}     # log-odds, after a click
BETA_EXPOSURE = {"email": 0.25, "sms": 0.70, "app_push": 0.20}                   # engaged, no click needed
BETA_SOCIAL_VIEW = 0.12   # per viewed impression, capped
SOCIAL_VIEW_CAP = 8


def stratified_assign(seg: pd.Series, share: float, rng) -> np.ndarray:
    out = np.zeros(len(seg), dtype=bool)
    for s in seg.unique():
        idx = np.flatnonzero(seg.to_numpy() == s)
        k = int(round(share * len(idx)))
        out[rng.choice(idx, k, replace=False)] = True
    return out


# ============================================================================
# A) Retention experiment
# ============================================================================
def retention(d: pd.DataFrame, rng) -> None:
    # Truth churn risk: a logistic model fitted on all data (separate from the
    # out-of-fold model the analysis uses), scaled to a monthly hazard.
    truth_model = logit_pipe().fit(d[NUM + CAT], d["churned"])
    act = d[d["churned"] == 0].copy()
    h = HAZARD_SCALE * truth_model.predict_proba(act[NUM + CAT])[:, 1]
    q0 = 1 - (1 - h) ** RET_WINDOW_MONTHS

    # True relative effect of the offer: strong for month-to-month customers,
    # weaker on one-year contracts, slightly negative on two-year contracts
    # (contacting settled customers reminds some of them to shop around).
    eff = act["Contract"].map({"Month-to-month": 0.35, "One year": 0.15, "Two year": -0.15}).to_numpy()
    eff = eff + 0.05 * (act["PaymentMethod"] == "Electronic check").to_numpy()
    q1 = np.clip(q0 * (1 - eff), 0, 0.95)

    control = stratified_assign(act["segment"], RET_CONTROL_SHARE, rng)
    treated = ~control
    churn90 = rng.random(len(act)) < np.where(treated, q1, q0)

    stay = ~churn90
    discount_cost = np.where(treated & stay, RET_DISCOUNT * act["arpu"] * RET_DISCOUNT_MONTHS, 0.0)
    contact_cost = np.where(treated, RET_CONTACT_COST, 0.0)

    obs = pd.DataFrame({"customer_id": act["customer_id"], "group": np.where(treated, "offer", "control"),
                        "churned_90d": churn90.astype(int),
                        "discount_cost": discount_cost.round(2), "contact_cost": contact_cost})
    clv_truth = clv(act["arpu"].to_numpy(), h)
    truth = pd.DataFrame({"customer_id": act["customer_id"], "q0": q0, "q1": q1,
                          "tau": q0 - q1, "clv_truth": clv_truth})
    obs.to_csv(CAMPAIGN / "retention_experiment.csv", index=False)
    truth.to_parquet(TRUTH / "retention_truth.parquet", index=False)
    print(f"s04A: {len(act)} active customers, {treated.sum()} offered, "
          f"churn offer {churn90[treated].mean():.1%} vs control {churn90[control].mean():.1%}")


# ============================================================================
# B) Multichannel cross-sell
# ============================================================================
def build_touches(el: pd.DataFrame, rng) -> pd.DataFrame:
    """All touches that *would* be sent if nobody converted (outcomes drawn now)."""
    n = len(el)
    senior = el["senior"].to_numpy()
    fiber = (el["InternetService"] == "Fiber optic").to_numpy()
    reach = {
        "email": rng.random(n) < 0.85,
        "sms": rng.random(n) < 0.60,
        "app_push": rng.random(n) < (0.65 - 0.30 * senior + 0.10 * fiber),
        "paid_social": rng.random(n) < (0.45 - 0.20 * senior),
    }
    eng = el["engagement"].to_numpy()
    rows = []
    for ch in CHANNELS:
        if ch == "paid_social":
            days_mat = rng.random((n, XS_DAYS)) < SOCIAL_DAILY_IMPRESSION_P
            ii, dd = np.nonzero(days_mat & reach[ch][:, None])
            days = dd + 1
        else:
            sched = np.array(SCHEDULE[ch])
            ii = np.repeat(np.flatnonzero(reach[ch]), len(sched))
            days = np.tile(sched, reach[ch].sum())
        m = len(ii)
        delivered = rng.random(m) < P_DELIVER[ch]
        engaged = delivered & (rng.random(m) < P_ENGAGE[ch])
        clicked = engaged & (rng.random(m) < np.clip(P_CLICK[ch] * eng[ii], 0, 0.9))
        rows.append(pd.DataFrame({"i": ii, "channel": ch, "day": days, "delivered": delivered,
                                  "engaged": engaged, "clicked": clicked}))
    return pd.concat(rows, ignore_index=True)


def daily_hazards(base_logit: np.ndarray, t: pd.DataFrame, exclude=()) -> np.ndarray:
    """Daily conversion hazard per customer and day, given touches (minus excluded channels)."""
    n = len(base_logit)
    lo = np.repeat(base_logit[:, None], XS_DAYS, axis=1)
    tt = t[~t["channel"].isin(exclude)]
    for ch in CHANNELS:
        c = tt[tt["channel"] == ch]
        # first click day per customer -> persistent effect from that day on
        fc = c[c["clicked"]].groupby("i")["day"].min()
        on = np.zeros((n, XS_DAYS), dtype=bool)
        on[fc.index.to_numpy()] = np.arange(1, XS_DAYS + 1)[None, :] >= fc.to_numpy()[:, None]
        lo += BETA_CLICK[ch] * on
        if ch == "paid_social":
            v = c[c["engaged"]]
            cnt = np.zeros((n, XS_DAYS))
            np.add.at(cnt, (v["i"].to_numpy(), v["day"].to_numpy() - 1), 1)
            lo += BETA_SOCIAL_VIEW * np.minimum(np.cumsum(cnt, axis=1), SOCIAL_VIEW_CAP)
        else:
            fe = c[c["engaged"]].groupby("i")["day"].min()
            on = np.zeros((n, XS_DAYS), dtype=bool)
            on[fe.index.to_numpy()] = np.arange(1, XS_DAYS + 1)[None, :] >= fe.to_numpy()[:, None]
            lo += BETA_EXPOSURE[ch] * on
    return 1 / (1 + np.exp(-lo))


def p_convert(h: np.ndarray) -> np.ndarray:
    return 1 - np.prod(1 - h, axis=1)


def cross_sell(d: pd.DataFrame, rng) -> None:
    el = d[(d["churned"] == 0) & (d["has_internet"] == 1) &
           ((d["OnlineSecurity"] == 0) | (d["TechSupport"] == 0))].copy().reset_index(drop=True)
    n = len(el)
    el["engagement"] = np.exp(rng.normal(0, 0.5, n)) * np.where(el["senior"] == 1, 0.7, 1.0)
    fiber = (el["InternetService"] == "Fiber optic").to_numpy()
    base_logit = (-7.7 + 0.5 * fiber + 0.4 * (el["n_addons"] >= 2).to_numpy()
                  + 0.3 * ((el["Partner"] + el["Dependents"]) > 0).to_numpy()
                  + 0.5 * np.log(el["engagement"].to_numpy()))

    holdout = stratified_assign(el["segment"], XS_HOLDOUT_SHARE, rng)
    touches = build_touches(el, rng)
    touches = touches[~holdout[touches["i"].to_numpy()]]

    h_all = daily_hazards(base_logit, touches)
    h_none = daily_hazards(base_logit, touches.iloc[0:0])
    h_all[holdout] = h_none[holdout]

    # Realised conversion day (first day the daily draw falls under the hazard).
    u = rng.random((n, XS_DAYS))
    hit = u < h_all
    conv = hit.any(axis=1)
    conv_day = np.where(conv, hit.argmax(axis=1) + 1, 0)

    # Touches stop once a customer converts; same-day touches before conversion are kept.
    keep = (~conv[touches["i"].to_numpy()]) | (touches["day"].to_numpy() <= conv_day[touches["i"].to_numpy()])
    log = touches[keep].copy()

    # ---- truth: expected conversions and channel removal effects (treated only)
    tr = ~holdout
    e_all = p_convert(h_all)[tr].sum()
    e_none = p_convert(h_none)[tr].sum()
    rem = {}
    for ch in CHANNELS:
        h_wo = daily_hazards(base_logit, touches, exclude=(ch,))
        rem[ch] = e_all - p_convert(h_wo)[tr].sum()
    truth = pd.DataFrame({"channel": CHANNELS, "removal_effect": [rem[c] for c in CHANNELS]})
    truth["true_share"] = truth["removal_effect"] / truth["removal_effect"].sum()
    truth["expected_conversions_all"] = e_all
    truth["expected_conversions_no_campaign"] = e_none
    truth["true_incremental_total"] = e_all - e_none
    truth.to_csv(TRUTH / "crosssell_channel_truth.csv", index=False)

    # ---- observed tables (what a CRM / marketing platform would export)
    ids = el["customer_id"].to_numpy()
    log["customer_id"] = ids[log["i"].to_numpy()]
    log["cost"] = np.where(log["delivered"], log["channel"].map(CHANNEL_COST), 0.0)
    log = log.sort_values(["customer_id", "day", "channel"])
    log[["customer_id", "channel", "day", "delivered", "engaged", "clicked", "cost"]].to_csv(
        CAMPAIGN / "crosssell_touches.csv", index=False)
    pd.DataFrame({"customer_id": ids[conv], "conversion_day": conv_day[conv]}).to_csv(
        CAMPAIGN / "crosssell_conversions.csv", index=False)
    pd.DataFrame({"customer_id": ids, "group": np.where(holdout, "holdout", "targeted")}).to_csv(
        CAMPAIGN / "crosssell_assignment.csv", index=False)

    # Salesforce-shaped exports: Campaign and CampaignMember objects.
    camp = pd.DataFrame([{"Id": f"701XS{ch[:3].upper()}", "Name": f"Secure+Support add-on Q1 - {ch}",
                          "Type": {"email": "Email", "sms": "SMS", "app_push": "Push Notification",
                                   "paid_social": "Advertisement"}[ch],
                          "Status": "Completed", "StartDate": "2026-01-05", "EndDate": "2026-02-01",
                          "ActualCost": round(log.loc[log["channel"] == ch, "cost"].sum(), 2)}
                         for ch in CHANNELS])
    camp.to_csv(CAMPAIGN / "sf_campaign.csv", index=False)
    g = log.groupby(["customer_id", "channel"]).agg(
        engaged=("engaged", "any"), clicked=("clicked", "any")).reset_index()
    g["CampaignId"] = g["channel"].map(dict(zip(CHANNELS, camp["Id"])))
    g["Status"] = np.select([g["clicked"], g["engaged"]], ["Responded", "Opened"], "Sent")
    g["HasResponded"] = g["clicked"]
    g = g.rename(columns={"customer_id": "ContactId"})
    g[["CampaignId", "ContactId", "Status", "HasResponded"]].to_csv(
        CAMPAIGN / "sf_campaign_member.csv", index=False)

    print(f"s04B: {n} eligible, {tr.sum()} targeted, {holdout.sum()} holdout; "
          f"conv targeted {conv[tr].mean():.1%} vs holdout {conv[holdout].mean():.1%}; "
          f"true incremental {e_all - e_none:.0f}")
    print(truth.round(3))


def main() -> None:
    rng = np.random.default_rng(SEED)
    for p in (CAMPAIGN, TRUTH):
        p.mkdir(parents=True, exist_ok=True)
    d = (pd.read_parquet(PROCESSED / "customers.parquet")
           .merge(pd.read_parquet(PROCESSED / "segments.parquet"), on="customer_id"))
    retention(d, rng)
    cross_sell(d, rng)


if __name__ == "__main__":
    main()
