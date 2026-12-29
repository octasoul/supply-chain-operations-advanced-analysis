# Supply-Chain Operations Dataset for Advanced Analysis

> **The Manhattan Project · Data Science & EDA Portfolio — EDA Project 12**

Advanced multi-echelon inventory analytics on **3,000 SKU-facility records**, constructing an **ABC × XYZ segmentation matrix**, quantifying upstream **Bullwhip amplification** from fulfillment to factory, and correlating forecast `MAPE` with `OTIF`.

## Verified Key Findings & Metrics

| Metric | Value |
|---|---|
| Rows | `3000` |
| Columns | `18` |
| Missing Values | `0` |
| Class A Value Share Pct | `79.98` |
| Factory Bullwhip | `1.784` |
| Local Bullwhip | `1.332` |
| Bullwhip Anova P | `4.33e-289` |
| Mape Otif Corr | `-0.6075` |
| Mape Otif P | `3.87e-302` |
| Mean Otif Pct | `94.94` |

## Visualizations

![Sc Adv Abc Xyz Matrix](outputs/sc_adv_abc_xyz_matrix.png)

![Sc Adv Bullwhip Tiers](outputs/sc_adv_bullwhip_tiers.png)

![Sc Adv Forecast Otif Tradeoff](outputs/sc_adv_forecast_otif_tradeoff.png)

## Project Structure

```text
├── data/supply_chain_operations_advanced.csv
├── notebooks/supply_chain_operations_advanced_eda.ipynb
├── outputs/
│   ├── abc_pareto_summary.csv
│   ├── abc_xyz_otif_matrix.csv
│   ├── echelon_bullwhip_summary.csv
│   ├── sc_adv_abc_xyz_matrix.png
│   ├── sc_adv_bullwhip_tiers.png
│   ├── sc_adv_forecast_otif_tradeoff.png
│   └── summary.json
├── src/
│   ├── __init__.py
│   ├── generate_data.py
│   └── analyze.py
├── tests/test_eda.py
├── requirements.txt
└── README.md
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.generate_data
python -m src.analyze
python -m pytest -v
```
