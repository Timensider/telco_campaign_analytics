"""Step 3: churn model, churn drivers per segment, and customer lifetime value.

Predictions used later are out-of-fold (cross_val_predict), so no customer is
scored by a model that saw its own label.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (CLV_HORIZON_MONTHS, GROSS_MARGIN, HAZARD_SCALE,
                    MONTHLY_DISCOUNT_RATE, OUT, PROCESSED, SEED)

NUM = ["tenure", "arpu", "n_addons", "senior", "Partner", "Dependents", "PaperlessBilling",
       "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
       "StreamingTV", "StreamingMovies", "has_phone"]
CAT = ["Contract", "InternetService", "PaymentMethod"]


def logit_pipe():
    pre = ColumnTransformer([("num", StandardScaler(), NUM),
                             ("cat", OneHotEncoder(drop="first"), CAT)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))


def gbm_pipe():
    pre = ColumnTransformer([("num", "passthrough", NUM),
                             ("cat", OneHotEncoder(), CAT)])
    return make_pipeline(pre, HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=300, random_state=SEED))


def _support(g: pd.DataFrame, feat: str, floor: float = 0.05) -> bool:
    """True if a feature varies enough inside the segment to interpret its coefficient."""
    for c in CAT:
        if feat.startswith(c + "_"):
            share = (g[c] == feat[len(c) + 1:]).mean()
            return floor <= share <= 1 - floor
    s = g[feat]
    if set(s.unique()) <= {0, 1}:
        return floor <= s.mean() <= 1 - floor
    return s.std() > 0


def clv(arpu, hazard):
    t = np.arange(1, CLV_HORIZON_MONTHS + 1)
    surv = (1 - hazard[:, None]) ** t[None, :]
    disc = (1 + MONTHLY_DISCOUNT_RATE) ** -t[None, :]
    return (arpu[:, None] * GROSS_MARGIN * surv * disc).sum(axis=1)


def main() -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "customers.parquet").merge(
        pd.read_parquet(PROCESSED / "segments.parquet"), on="customer_id")
    X, y = d[NUM + CAT], d["churned"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    res = []
    preds = {}
    for name, pipe in [("logistic", logit_pipe()), ("gradient_boosting", gbm_pipe())]:
        p = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
        preds[name] = p
        res.append({"model": name, "auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p)})
    res = pd.DataFrame(res).round(4)
    best = res.sort_values("auc", ascending=False).iloc[0]["model"]
    # Prefer the simpler model unless the complex one is clearly better.
    gap = res.set_index("model").loc["gradient_boosting", "auc"] - res.set_index("model").loc["logistic", "auc"]
    chosen = "gradient_boosting" if gap > 0.01 else "logistic"
    d["p_churn"] = preds[chosen]

    # Per-segment discrimination and drivers (logistic, standardised coefficients).
    seg_rows, drivers = [], []
    for seg, g in d.groupby("segment"):
        seg_rows.append({"segment": seg, "customers": len(g), "churn_rate": g["churned"].mean(),
                         "auc_within_segment": roc_auc_score(g["churned"], g["p_churn"])
                         if g["churned"].nunique() > 1 else np.nan})
        m = logit_pipe().fit(g[NUM + CAT], g["churned"])
        names = m[0].get_feature_names_out()
        coefs = m[-1].coef_[0]
        top = pd.Series(coefs, index=[n.split("__", 1)[1] for n in names])
        # Skip features that barely vary inside the segment (e.g. fibre inside the
        # fibre segment): their coefficients rest on a handful of customers.
        top = top[[_support(g, f) for f in top.index]]
        top = top.sort_values(key=abs, ascending=False).head(4)
        for feat, c in top.items():
            drivers.append({"segment": seg, "feature": feat, "coef": round(c, 3),
                            "direction": "raises churn" if c > 0 else "lowers churn"})
    seg_perf = pd.DataFrame(seg_rows).round(3)

    # CLV on the scaled monthly hazard (see HAZARD_SCALE in config).
    d["hazard_month"] = HAZARD_SCALE * d["p_churn"]
    d["clv"] = clv(d["arpu"].to_numpy(), d["hazard_month"].to_numpy())
    clv_seg = (d.groupby("segment")
                 .agg(customers=("customer_id", "size"), arpu=("arpu", "mean"),
                      p_churn=("p_churn", "mean"), clv_mean=("clv", "mean"), clv_total=("clv", "sum"))
                 .round(2).sort_values("clv_mean", ascending=False))
    clv_seg["clv_share"] = (clv_seg["clv_total"] / clv_seg["clv_total"].sum()).round(3)

    res["chosen"] = res["model"].eq(chosen)
    res.to_csv(OUT / "churn_model_comparison.csv", index=False)
    seg_perf.to_csv(OUT / "churn_by_segment.csv", index=False)
    pd.DataFrame(drivers).to_csv(OUT / "churn_drivers_by_segment.csv", index=False)
    clv_seg.to_csv(OUT / "clv_by_segment.csv")
    d[["customer_id", "segment", "p_churn", "hazard_month", "clv"]].to_parquet(
        PROCESSED / "scores.parquet", index=False)
    print("s03: models\n", res, f"\n    chosen: {chosen} (best by AUC: {best})")
    print(clv_seg)
    return d


if __name__ == "__main__":
    main()
