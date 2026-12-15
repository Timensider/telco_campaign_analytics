"""Step 2: customer segmentation with k-means (checked against a Gaussian mixture).

Churn is deliberately left out of the clustering features: segments describe
who the customers are and what they buy, and churn is then compared across them.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from config import OUT, PROCESSED, SEED

K = 4  # chosen for interpretability; see the selection table and the method note


def features(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "tenure": d["tenure"],
        "arpu": d["arpu"],
        "n_addons": d["n_addons"],
        "fiber": (d["InternetService"] == "Fiber optic").astype(int),
        "has_internet": d["has_internet"],
        "contract_months": d["Contract"].map({"Month-to-month": 0, "One year": 12, "Two year": 24}),
        "auto_pay": d["auto_pay"],
        "senior": d["senior"],
        "family": ((d["Partner"] + d["Dependents"]) > 0).astype(int),
        "paperless": d["PaperlessBilling"],
        "multi_lines": d["MultipleLines"],
    })


def name_segment(c: pd.Series) -> str:
    """Name a cluster from its centre, so names survive label reshuffles."""
    if c["has_internet"] < 0.5:
        return "Phone-only basics"
    if c["tenure"] > 45:
        return "Loyal bundlers"
    if c["fiber"] > 0.5:
        return "Fiber, early tenure"
    return "DSL mid-value"


def main() -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "customers.parquet")
    X = features(d)
    Z = StandardScaler().fit_transform(X)

    # 1) How many clusters? Silhouette for k-means, BIC for a diagonal Gaussian mixture.
    rows = []
    for k in range(2, 9):
        km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
        sil = silhouette_score(Z, km.labels_, sample_size=4000, random_state=SEED)
        rows.append({"k": k, "silhouette": round(sil, 3), "inertia": round(km.inertia_)})
    sel = pd.DataFrame(rows)

    # 2) Final model and stability across random starts.
    km = KMeans(K, n_init=50, random_state=SEED).fit(Z)
    labels = km.labels_
    ari = [adjusted_rand_score(labels, KMeans(K, n_init=10, random_state=s).fit(Z).labels_)
           for s in range(1, 11)]
    gmm = GaussianMixture(K, covariance_type="full", random_state=SEED, n_init=3).fit(Z)
    ari_gmm = adjusted_rand_score(labels, gmm.predict(Z))

    centres = X.groupby(labels).mean()
    names = {i: name_segment(centres.loc[i]) for i in centres.index}
    assert len(set(names.values())) == K, names
    d["segment"] = pd.Series(labels).map(names).values

    prof = (d.assign(fiber=X["fiber"], contract_months=X["contract_months"])
              .groupby("segment")
              .agg(customers=("customer_id", "size"),
                   arpu=("arpu", "mean"),
                   tenure=("tenure", "mean"),
                   n_addons=("n_addons", "mean"),
                   fiber_share=("fiber", "mean"),
                   month_to_month_share=("Contract", lambda s: (s == "Month-to-month").mean()),
                   auto_pay_share=("auto_pay", "mean"),
                   senior_share=("senior", "mean"),
                   churn_rate=("churned", "mean"))
              .round(3)
              .sort_values("arpu", ascending=False))
    prof["share_of_base"] = (prof["customers"] / len(d)).round(3)

    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "segment_k_selection.csv", index=False)
    prof.to_csv(OUT / "segment_profiles.csv")
    pd.DataFrame({"check": ["kmeans_restart_ARI_min", "kmeans_restart_ARI_mean", "kmeans_vs_gmm_ARI"],
                  "value": [round(min(ari), 3), round(float(np.mean(ari)), 3), round(ari_gmm, 3)]}
                 ).to_csv(OUT / "segment_stability.csv", index=False)
    d[["customer_id", "segment"]].to_parquet(PROCESSED / "segments.parquet", index=False)
    print("s02: segments\n", prof[["customers", "arpu", "tenure", "churn_rate"]])
    print(f"    silhouette k={K}: {sel.set_index('k').loc[K,'silhouette']}, "
          f"restart ARI min {min(ari):.2f}, k-means vs GMM ARI {ari_gmm:.2f}")
    return d


if __name__ == "__main__":
    main()
