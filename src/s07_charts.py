"""Step 7: four charts for the README and the interview."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CHANNELS, CHARTS, OUT

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150})


def segments():
    p = pd.read_csv(OUT / "clv_by_segment.csv").set_index("segment")
    p["customer_share"] = p["customers"] / p["customers"].sum()
    p = p.sort_values("clv_share")
    y = np.arange(len(p))
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.barh(y + 0.19, p["customer_share"] * 100, 0.36, color=SERIES[0], label="Share of customers")
    ax.barh(y - 0.19, p["clv_share"] * 100, 0.36, color=SERIES[1], label="Share of customer lifetime value")
    for yi, (a, b) in enumerate(zip(p["customer_share"], p["clv_share"])):
        ax.text(a * 100 + 0.8, yi + 0.19, f"{a:.0%}", va="center", fontsize=8.5, color=INK)
        ax.text(b * 100 + 0.8, yi - 0.19, f"{b:.0%}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, p.index)
    ax.set_xlabel("%")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    ax.set_title("Loyal bundlers: a quarter of customers, half of lifetime value", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(CHARTS / "segments_customers_vs_value.png")
    plt.close(fig)


def retention():
    seg = pd.read_csv(OUT / "retention_uplift_by_segment.csv").rename(columns={"segment": "group"})
    risk = pd.read_csv(OUT / "retention_uplift_by_risk_band.csv").rename(columns={"risk_band": "group"})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True)
    for ax, df, title in [(axes[0], risk, "By churn-risk band"), (axes[1], seg, "By segment")]:
        df = df[df["group"] != "All customers"].iloc[::-1]
        y = np.arange(len(df))
        err = [df["uplift_pp"] - df["uplift_ci_low_pp"], df["uplift_ci_high_pp"] - df["uplift_pp"]]
        ax.errorbar(df["uplift_pp"], y, xerr=err, fmt="o", color=SERIES[0], ecolor=SERIES[0],
                    elinewidth=2, capsize=0, markersize=7)
        ax.axvline(0, color=INK2, lw=1)
        ax.set_yticks(y, [g.split(" (")[0] for g in df["group"]])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Churn reduction, percentage points (95% CI)")
    fig.suptitle("The retention offer works on high-risk customers, not on settled ones",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(CHARTS / "retention_uplift.png")
    plt.close(fig)


def attribution():
    s = pd.read_csv(OUT / "eval_attribution_shares_vs_truth.csv", index_col="channel").loc[CHANNELS]
    methods = ["last_click", "last_touch", "first_touch", "linear", "markov"]
    labels = {"last_click": "Last click", "last_touch": "Last touch", "first_touch": "First touch",
              "linear": "Linear", "markov": "Markov"}
    x = np.arange(len(CHANNELS))
    w = 0.15
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for i, m in enumerate(methods):
        ax.bar(x + (i - 2) * w, s[m] * 100, w * 0.9, color=SERIES[i], label=labels[m])
    ax.scatter(x, s["truth"] * 100, marker="_", s=900, color=INK, linewidths=2.5, zorder=3,
               label="True share (simulation)")
    ax.set_xticks(x, ["Email", "SMS", "App push", "Paid social"])
    ax.set_ylabel("Share of credited conversions, %")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, fontsize=8.5, loc="upper right")
    ax.set_ylim(0, 55)
    ax.set_title("No attribution rule recovers the true channel ranking", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(CHARTS / "attribution_vs_truth.png")
    plt.close(fig)


def funnel():
    f_all = pd.read_csv(OUT / "powerbi" / "kpi_customer_funnel.csv")
    side = f_all.loc[f_all["stage"] == "converted without a click", "customers"].iloc[0]
    f = f_all[f_all["stage"] != "converted without a click"]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f["customers"], color=SERIES[0], height=0.6)
    top = f["customers"].iloc[0]
    for yi, v in zip(y, f["customers"]):
        ax.text(v + top * 0.01, yi, f"{v:,}  ({v / top:.0%})", va="center", fontsize=8.5)
    ax.set_yticks(y, [s.capitalize() for s in f["stage"]])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, top * 1.25)
    ax.set_xlabel("Targeted customers reaching each stage")
    ax.text(0.99, 0.02, f"Plus {side:,} conversions without any click\n(SMS text, social views or organic)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK2)
    conv = f["customers"].iloc[-1] + side
    ax.set_title(f"Cross-sell funnel: {top:,} targeted customers, {conv / top:.0%} converted",
                 loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(CHARTS / "crosssell_funnel.png")
    plt.close(fig)


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    segments()
    retention()
    attribution()
    funnel()
    print(f"s07: charts in {CHARTS}")


if __name__ == "__main__":
    main()
