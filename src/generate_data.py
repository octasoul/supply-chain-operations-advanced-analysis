from pathlib import Path
import numpy as np
import pandas as pd


def generate_supply_chain_advanced_dataset(n_rows: int = 3000, seed: int = 112) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tiers = ["Local Fulfillment", "Regional DC", "Factory"]
    lines = ["Precision Electronics", "Automotive Spares", "Medical Devices", "Industrial Controls", "Consumer Tech"]

    rows = []
    # First generate base usage value & CV so ABC-XYZ segments are mathematically exact
    for i in range(n_rows):
        tier = str(rng.choice(tiers, p=[0.42, 0.36, 0.22]))
        line = str(rng.choice(lines))
        unit_cost = round(float(np.clip(np.exp(rng.normal(3.6, 0.95)), 4.5, 1450.0)), 2)
        ann_demand = int(np.clip(np.exp(rng.normal(7.1, 0.95)), 80, 32000))
        usage_val = round(unit_cost * ann_demand, 2)
        demand_cv = round(float(np.clip(rng.gamma(2.1, 0.16), 0.05, 0.95)), 3)

        bullwhip = round(float(np.clip(
            1.05 + (0.18 if tier == "Regional DC" else (0.44 if tier == "Factory" else 0.0)) + 0.85 * demand_cv + rng.normal(0, 0.14),
            0.92,
            2.95,
        )), 3)
        mape = round(float(np.clip(8.0 + 28.0 * demand_cv + rng.normal(0, 3.8), 4.0, 48.0)), 2)
        safety_stock = int(np.clip(round((ann_demand / 365.0) * 14.0 * (1.0 + 1.8 * demand_cv) * rng.uniform(0.85, 1.2)), 5, 4500))
        hold_cost = round(safety_stock * unit_cost * 0.22, 2)

        stockout_lam = 0.2 + 2.4 * demand_cv + 0.03 * max(0, mape - 18) - (0.35 if tier == "Factory" else 0.0)
        stockouts = int(np.clip(rng.poisson(max(0.1, stockout_lam)), 0, 12))
        fill_rate = round(float(np.clip(99.2 - 1.65 * stockouts - 0.11 * mape + rng.normal(0, 1.0), 68.0, 99.9)), 2)
        otif = round(float(np.clip(fill_rate - 2.2 * max(0, bullwhip - 1.2) + rng.normal(0, 1.4), 62.0, 99.5)), 2)
        risk = round(float(np.clip(22 + 35 * demand_cv + 18 * (bullwhip - 1.0) + rng.normal(0, 8), 8, 95)), 1)

        rows.append({
            "sku_id": f"ADV_{i+1:05d}",
            "facility_tier": tier,
            "product_line": line,
            "unit_cost_usd": unit_cost,
            "annual_demand_units": ann_demand,
            "annual_usage_value_usd": usage_val,
            "demand_cv": demand_cv,
            "safety_stock_units": safety_stock,
            "holding_cost_usd": hold_cost,
            "forecast_mape_pct": mape,
            "bullwhip_ratio": bullwhip,
            "stockout_events": stockouts,
            "fill_rate_pct": fill_rate,
            "otif_pct": otif,
            "supplier_risk_score": risk,
        })

    df = pd.DataFrame(rows)
    # Compute cumulative Pareto ABC & volatility XYZ
    order = df["annual_usage_value_usd"].sort_values(ascending=False).index
    cum_share = df.loc[order, "annual_usage_value_usd"].cumsum() / df["annual_usage_value_usd"].sum()
    abc = pd.Series("C", index=df.index)
    abc.loc[cum_share[cum_share <= 0.80].index] = "A"
    abc.loc[cum_share[(cum_share > 0.80) & (cum_share <= 0.95)].index] = "B"
    df["abc_class"] = abc
    df["xyz_class"] = np.where(df["demand_cv"] <= 0.22, "X", np.where(df["demand_cv"] <= 0.42, "Y", "Z"))
    df["abc_xyz_segment"] = df["abc_class"] + df["xyz_class"]
    return df


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out = root / "data" / "supply_chain_operations_advanced.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_supply_chain_advanced_dataset()
    df.to_csv(out, index=False)
    print(f"Generated {out} with shape {df.shape}")


if __name__ == "__main__":
    main()
