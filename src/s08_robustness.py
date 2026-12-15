"""Step 8: robustness checks.

The main results come from ONE simulation run (SEED = 42) and fixed business
assumptions. This step asks two questions:

A) Seeds: if the campaigns were simulated again with other random draws,
   would the conclusions hold? Each run repeats steps 4-6 (simulate, analyse,
   check against the truth) in a temporary folder, so the project's real
   outputs are never touched.

B) Margin: would the recommendations change if the gross margin were 40% or
   80% instead of 60%? No re-run is needed: the value of saved customers and of
   extra sales is proportional to the margin, so it can be rescaled from the
   existing results.

Outputs (in outputs/):
    robustness_seed_runs.csv        one row per seed
    robustness_seed_summary.csv     the main checks, summarised over all seeds
    robustness_band_verdicts.csv    how often each risk band got each verdict
    robustness_margin.csv           net value and verdict by risk band, per margin
"""
import contextlib
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import s04_simulate_campaigns as s04
import s05_analyse as s05
import s06_evaluate_vs_truth as s06
from config import GROSS_MARGIN, OUT, XS_ADDON_MONTHS_VALUED, XS_ADDON_PRICE

SEEDS = range(1, 21)          # 20 extra simulation runs
MARGINS = [0.40, 0.60, 0.80]  # 60% is the value used everywhere else


# ---------------------------------------------------------------- A) seeds
@contextlib.contextmanager
def redirected(base: Path, seed: int):
    """Point steps 4-6 at a temporary folder and a new seed, then restore them.

    The three scripts read their folders and seed from module-level names
    (CAMPAIGN, TRUTH, OUT ...). Changing those names on the imported modules
    redirects every file they write, without editing the scripts.
    """
    targets = {
        s04: {"CAMPAIGN": base / "campaign", "TRUTH": base / "truth", "SEED": seed},
        s05: {"CAMPAIGN": base / "campaign", "OUT": base / "outputs",
              "POWERBI": base / "outputs" / "powerbi", "WAREHOUSE": base / "w.duckdb",
              "ROOT": base, "SEED": seed},
        s06: {"CAMPAIGN": base / "campaign", "TRUTH": base / "truth", "OUT": base / "outputs"},
    }
    saved = {m: {k: getattr(m, k) for k in new} for m, new in targets.items()}
    try:
        for m, new in targets.items():
            for k, v in new.items():
                setattr(m, k, v)
        yield
    finally:                                   # always put the real values back
        for m, old in saved.items():
            for k, v in old.items():
                setattr(m, k, v)


def run_one(seed: int) -> tuple[dict, pd.DataFrame]:
    """Simulate + analyse + evaluate once with `seed`; return the key results."""
    base = Path(tempfile.mkdtemp(prefix=f"telco_seed{seed}_"))
    try:
        with redirected(base, seed), contextlib.redirect_stdout(io.StringIO()):
            s04.main()
            s05.main()
            s06.main()
        out = base / "outputs"
        ev_seg = pd.read_csv(out / "eval_retention_vs_truth.csv")
        ev_band = pd.read_csv(out / "eval_retention_risk_band_vs_truth.csv")
        ev = pd.concat([ev_seg, ev_band])
        band = pd.read_csv(out / "retention_uplift_by_risk_band.csv")
        inc = pd.read_csv(out / "eval_incrementality_vs_truth.csv").iloc[0]
        att = pd.read_csv(out / "eval_attribution_error.csv", index_col=0)

        total = ev_seg[ev_seg["segment"] == "All customers"].iloc[0]
        row = {
            "seed": seed,
            # retention
            "ret_uplift_true_pp": total["true_uplift_pp"],
            "ret_uplift_est_pp": total["estimated_uplift_pp"],
            "ret_net_true_usd": total["true_net_value_usd"],
            "ret_net_est_usd": total["estimated_net_value_usd"],
            "ret_intervals_covering_truth": int(ev["ci_covers_truth"].sum() + ev["net_ci_covers_truth"].sum()),
            "ret_intervals_total": 2 * len(ev),
            # cross-sell
            "xs_incremental_true": inc["true_incremental_conversions"],
            "xs_incremental_est": inc["holdout_estimate"],
            "xs_holdout_ci_covers_truth": bool(inc["ci_covers_truth"]),
            "xs_organic_conversions": inc["expected_organic_conversions_in_targeted_group"],
        }
        for method in att.index:
            row[f"att_error_pp_{method}"] = att.loc[method, "mean_abs_error_pp"]
            row[f"att_ranking_ok_{method}"] = bool(att.loc[method, "channel_ranking_correct"])
        verdicts = band.loc[band["risk_band"] != "All customers", ["risk_band", "recommendation"]]
        verdicts.insert(0, "seed", seed)
        return row, verdicts
    finally:
        shutil.rmtree(base, ignore_errors=True)  # delete the temporary folder


def short_verdict(text: str) -> str:
    """'Exclude: works, but ...' -> 'Exclude'."""
    return text.split(":")[0]


def seed_checks() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, verdicts = [], []
    for seed in SEEDS:
        r, v = run_one(seed)
        rows.append(r)
        verdicts.append(v)
        print(f"  seed {seed:>2} done")
    runs = pd.DataFrame(rows)
    v = pd.concat(verdicts, ignore_index=True)
    v["verdict"] = v["recommendation"].map(short_verdict)
    band_verdicts = (pd.crosstab(v["risk_band"], v["verdict"])
                       .reindex(columns=["Target", "Borderline", "Exclude"], fill_value=0))

    methods = [c.replace("att_error_pp_", "") for c in runs.columns if c.startswith("att_error_pp_")]
    summary = pd.DataFrame([
        ("Runs", len(runs), ""),
        ("Retention: true uplift, range (pp)",
         f"{runs.ret_uplift_true_pp.min():.1f} to {runs.ret_uplift_true_pp.max():.1f}", ""),
        ("Retention: estimated uplift, range (pp)",
         f"{runs.ret_uplift_est_pp.min():.1f} to {runs.ret_uplift_est_pp.max():.1f}", ""),
        ("Retention: runs where the whole offer lost money (estimate)",
         f"{(runs.ret_net_est_usd < 0).sum()} of {len(runs)}", ""),
        ("Retention: intervals containing the truth",
         f"{runs.ret_intervals_covering_truth.sum()} of {runs.ret_intervals_total.sum()}",
         f"{runs.ret_intervals_covering_truth.sum() / runs.ret_intervals_total.sum():.1%}; about 95% expected"),
        ("Cross-sell: holdout interval contains the true extra sales",
         f"{runs.xs_holdout_ci_covers_truth.sum()} of {len(runs)}", "about 95% expected"),
        ("Cross-sell: holdout estimate minus truth, mean (sales)",
         f"{(runs.xs_incremental_est - runs.xs_incremental_true).mean():+.0f}",
         f"spread (std) {(runs.xs_incremental_est - runs.xs_incremental_true).std():.0f}"),
    ] + [
        (f"Attribution, {m}: mean error (pp) / runs with correct ranking",
         f"{runs[f'att_error_pp_{m}'].mean():.1f} / {runs[f'att_ranking_ok_{m}'].sum()} of {len(runs)}", "")
        for m in methods
    ], columns=["check", "result", "note"])
    return runs, summary, band_verdicts


# ---------------------------------------------------------------- B) margin
def verdict(uplift_hi, net_lo, net_hi, uplift_lo) -> str:
    """Same rules as s05_analyse.uplift_table, short form."""
    if uplift_hi < 0:
        return "Exclude (raises churn)"
    if net_lo > 0:
        return "Target"
    if net_hi < 0:
        return "Exclude"
    return "Borderline"


def margin_check() -> pd.DataFrame:
    """Rescale value (not cost) from the 60% results to other margins."""
    band = pd.read_csv(OUT / "retention_uplift_by_risk_band.csv")
    rows = []
    for m in MARGINS:
        k = m / GROSS_MARGIN
        for _, r in band.iterrows():
            cost = r["cost_usd"]
            # value = net + cost; value scales with the margin, cost does not
            net = (r["net_value_usd"] + cost) * k - cost
            lo = (r["net_ci_low_usd"] + cost) * k - cost
            hi = (r["net_ci_high_usd"] + cost) * k - cost
            rows.append({"margin": f"{m:.0%}", "risk_band": r["risk_band"],
                         "net_value_usd": round(net), "net_ci": f"{lo:,.0f} to {hi:,.0f}",
                         "verdict": "" if r["risk_band"] == "All customers"
                         else verdict(r["uplift_ci_high_pp"], lo, hi, r["uplift_ci_low_pp"])})
    lift = pd.read_csv(OUT / "crosssell_holdout_lift.csv").iloc[0]
    for m in MARGINS:
        margin_usd = lift["incremental_conversions"] * XS_ADDON_PRICE * XS_ADDON_MONTHS_VALUED * m
        roi = (margin_usd - lift["campaign_cost_usd"]) / lift["campaign_cost_usd"]
        rows.append({"margin": f"{m:.0%}", "risk_band": "Cross-sell campaign (ROI)",
                     "net_value_usd": round(margin_usd - lift["campaign_cost_usd"]),
                     "net_ci": "", "verdict": f"ROI {roi:.1f}"})
    return pd.DataFrame(rows)


def main():
    print("s08: robustness over", len(SEEDS), "seeds (takes a minute or two)")
    runs, summary, band_verdicts = seed_checks()
    margins = margin_check()
    runs.round(3).to_csv(OUT / "robustness_seed_runs.csv", index=False)
    summary.to_csv(OUT / "robustness_seed_summary.csv", index=False)
    band_verdicts.to_csv(OUT / "robustness_band_verdicts.csv")
    margins.to_csv(OUT / "robustness_margin.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.to_string(index=False))
    print(band_verdicts)
    print(margins.to_string(index=False))


if __name__ == "__main__":
    main()
