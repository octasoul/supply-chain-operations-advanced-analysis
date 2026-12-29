import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def run_analysis(project_root: Path | None = None) -> dict:
    root = Path(project_root) if project_root else Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(root / "data" / "supply_chain_operations_advanced.csv")

    abc_summary = (
        df.groupby("abc_class")
        .agg(
            skus=("sku_id", "count"),
            usage_value_usd=("annual_usage_value_usd", "sum"),
            avg_holding_cost_usd=("holding_cost_usd", "mean"),
            avg_otif_pct=("otif_pct", "mean"),
        )
        .round(2)
    )
    abc_summary["value_share_pct"] = (abc_summary["usage_value_usd"] / abc_summary["usage_value_usd"].sum() * 100).round(2)
    abc_summary.to_csv(out_dir / "abc_pareto_summary.csv")

    abc_xyz_otif = df.pivot_table(index="abc_class", columns="xyz_class", values="otif_pct", aggfunc="mean").round(2)
    abc_xyz_otif.to_csv(out_dir / "abc_xyz_otif_matrix.csv")

    tier_bullwhip = (
        df.groupby("facility_tier")
        .agg(skus=("sku_id", "count"), avg_bullwhip=("bullwhip_ratio", "mean"), avg_otif_pct=("otif_pct", "mean"), avg_mape_pct=("forecast_mape_pct", "mean"))
        .round(3)
        .sort_values("avg_bullwhip")
    )
    tier_bullwhip.to_csv(out_dir / "echelon_bullwhip_summary.csv")

    r_mape_otif, p_mape_otif = stats.pearsonr(df["forecast_mape_pct"], df["otif_pct"])
    _, tier_p = stats.f_oneway(*[g["bullwhip_ratio"].values for _, g in df.groupby("facility_tier")])

    sns.set_theme(style="whitegrid", context="notebook")

    # Chart 1: ABC-XYZ OTIF matrix & SKU/Value share
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    sns.heatmap(abc_xyz_otif.loc[["A", "B", "C"], ["X", "Y", "Z"]], annot=True, fmt=".1f", cmap="YlGn", linewidths=0.6, ax=axes[0], cbar_kws={"label": "Mean OTIF (%)"})
    axes[0].set_title("ABC × XYZ Segmentation: Mean OTIF (%)", fontweight="bold")
    axes[0].set_xlabel("Demand Volatility (X=Stable, Z=Erratic)")
    axes[0].set_ylabel("Value Tier (ABC)")

    ab = abc_summary.loc[["A", "B", "C"]].reset_index()
    ab["sku_share_pct"] = (ab["skus"] / len(df) * 100).round(1)
    ab_m = ab.melt(id_vars="abc_class", value_vars=["sku_share_pct", "value_share_pct"], var_name="Metric", value_name="Pct")
    ab_m["Metric"] = ab_m["Metric"].map({"sku_share_pct": "% of SKUs", "value_share_pct": "% of Usage Value"})
    sns.barplot(data=ab_m, x="abc_class", y="Pct", hue="Metric", palette=["#94A3B8", "#2563EB"], ax=axes[1])
    axes[1].set_title("Pareto Concentration: SKU Share vs. Value Share", fontweight="bold")
    axes[1].set_xlabel("ABC Class")
    axes[1].set_ylabel("Share (%)")
    axes[1].legend(title="")
    plt.tight_layout()
    fig.savefig(out_dir / "sc_adv_abc_xyz_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 2: Bullwhip effect across multi-echelon tiers
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    tier_order = ["Local Fulfillment", "Regional DC", "Factory"]
    sns.boxplot(data=df, x="facility_tier", y="bullwhip_ratio", order=tier_order, hue="facility_tier", palette="Oranges", legend=False, ax=axes[0])
    axes[0].axhline(1.0, color="#0F172A", ls="--", lw=1.2)
    axes[0].set_title(f"Bullwhip Amplification Up the Echelon (p = {tier_p:.2e})", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Bullwhip Variance Ratio")

    sns.boxplot(data=df, x="facility_tier", y="otif_pct", order=tier_order, hue="facility_tier", palette="Blues", legend=False, ax=axes[1])
    axes[1].set_title("OTIF Service Degradation Under Upstream Amplification", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("On-Time In-Full (%)")
    plt.tight_layout()
    fig.savefig(out_dir / "sc_adv_bullwhip_tiers.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Chart 3: Forecast MAPE vs OTIF & Stockouts
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    sample = df.sample(min(1000, len(df)), random_state=42)
    sns.regplot(data=sample, x="forecast_mape_pct", y="otif_pct", scatter_kws={"alpha": 0.35, "s": 22}, line_kws={"color": "#DC2626"}, ax=axes[0])
    axes[0].set_title(f"Forecast Error (MAPE) vs. OTIF (r = {r_mape_otif:.2f})", fontweight="bold")
    axes[0].set_xlabel("Forecast MAPE (%)")
    axes[0].set_ylabel("OTIF (%)")

    xyz_so = df.groupby("xyz_class")["stockout_events"].mean().reindex(["X", "Y", "Z"]).reset_index()
    sns.barplot(data=xyz_so, x="xyz_class", y="stockout_events", hue="xyz_class", palette="Reds", legend=False, ax=axes[1])
    for idx, val in enumerate(xyz_so["stockout_events"]):
        axes[1].text(idx, val + 0.04, f"{val:.2f}", ha="center", fontweight="bold")
    axes[1].set_ylim(0, xyz_so["stockout_events"].max() + 0.4)
    axes[1].set_title("Annual Stockout Events Escalate from X to Z Volatility", fontweight="bold")
    axes[1].set_xlabel("XYZ Volatility Tier")
    axes[1].set_ylabel("Mean Stockout Events / Year")
    plt.tight_layout()
    fig.savefig(out_dir / "sc_adv_forecast_otif_tradeoff.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "class_a_value_share_pct": float(abc_summary.loc["A", "value_share_pct"]),
        "factory_bullwhip": float(tier_bullwhip.loc["Factory", "avg_bullwhip"]),
        "local_bullwhip": float(tier_bullwhip.loc["Local Fulfillment", "avg_bullwhip"]),
        "bullwhip_anova_p": float(tier_p),
        "mape_otif_corr": round(float(r_mape_otif), 4),
        "mape_otif_p": float(p_mape_otif),
        "mean_otif_pct": round(float(df["otif_pct"].mean()), 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_analysis(), indent=2))
