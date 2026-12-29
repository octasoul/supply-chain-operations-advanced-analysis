from pathlib import Path
from src.analyze import run_analysis


def test_supply_chain_advanced_eda():
    root = Path(__file__).resolve().parent.parent
    res = run_analysis(root)
    assert res["rows"] == 3000
    assert res["missing_values"] == 0
    assert res["factory_bullwhip"] > res["local_bullwhip"]
    assert res["mape_otif_corr"] < -0.35
    for fname in [
        "summary.json",
        "abc_pareto_summary.csv",
        "abc_xyz_otif_matrix.csv",
        "echelon_bullwhip_summary.csv",
        "sc_adv_abc_xyz_matrix.png",
        "sc_adv_bullwhip_tiers.png",
        "sc_adv_forecast_otif_tradeoff.png",
    ]:
        assert (root / "outputs" / fname).exists()
