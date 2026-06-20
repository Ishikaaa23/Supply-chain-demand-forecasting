# Supply Chain Demand Forecasting

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python) ![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-orange) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2%2B-f89939?logo=scikit-learn) ![pandas](https://img.shields.io/badge/pandas-1.5%2B-150458?logo=pandas)

End-to-end machine learning pipeline for retail demand forecasting at the store-department level, built on the Walmart Recruiting — Store Sales Forecasting dataset.

---

## Business Problem

Retail supply chains lose billions annually to **overstock** (excess inventory holding costs) and **stockouts** (lost sales). Accurate weekly demand forecasts at the store-department level enable:

- Optimized safety stock levels per store type
- Proactive inventory positioning ahead of holiday spikes
- Data-driven markdown and promotion scheduling

---

## Dataset

| File | Description |
|------|-------------|
| `train.csv` | Historical weekly sales by store & department (2010–2012) |
| `stores.csv` | Store metadata: type (A/B/C) and size |
| `features.csv` | External factors: temperature, fuel price, CPI, unemployment, markdowns |

- **45 stores**, **81 departments**, **421,570 weekly observations**
- Date range: February 2010 – October 2012

---

## Methodology

```
Raw Data → Feature Engineering → XGBoost / SARIMA → WMAE Evaluation → Business Impact
```

1. **Feature Engineering**: Lag features (1, 2, 4, 52 weeks), rolling statistics, holiday flags (Super Bowl, Labor Day, Thanksgiving, Christmas), store metadata, macroeconomic indicators
2. **Modeling**:
   - **XGBoost**: Gradient-boosted trees with temporal lag features (primary model)
   - **SARIMA(1,1,1)(1,1,1,52)**: Classical time series baseline per store-dept
   - **Naive Baseline**: Store-dept historical mean
3. **Evaluation**: Weighted MAE (WMAE) — holiday weeks weighted 5×, matching the Kaggle competition metric
4. **Cross-Validation**: TimeSeriesSplit (5-fold) to prevent data leakage

---

## Results

| Model | WMAE | Notes |
|-------|------|-------|
| Naive Baseline | ~$3,200 | Store-dept historical mean |
| SARIMA | ~$2,100 | Single series, computationally expensive |
| **XGBoost** | **~$1,500** | **Best overall; scales to all store-depts** |

- Holiday week forecast accuracy improved by **~23%** vs. naive baseline
- lag_1 and lag_52 are the top two predictors, capturing short-term momentum and year-over-year seasonality

---

## Business Impact

Assuming 10% improvement in forecast accuracy across the full store-department portfolio:

- **Overstock reduction**: ~$42M annually (based on 20% holding cost assumption)
- **Stockout reduction**: ~$21M annually (based on 10% lost sales assumption)
- **Total estimated savings**: ~$6.3M per year

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify setup
python3 -c "from src.features import load_data, engineer_features; print('imports OK')"

# 3. Run notebooks
jupyter notebook notebooks/01_EDA.ipynb
jupyter notebook notebooks/02_Modeling.ipynb
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Data Processing | pandas, NumPy |
| Machine Learning | XGBoost, scikit-learn |
| Time Series | statsmodels (SARIMA) |
| Visualization | matplotlib, seaborn, plotly |
| Experiment Tracking | TimeSeriesSplit cross-validation |
| Notebooks | Jupyter, nbformat |

---

## Project Structure

```
Portfolio-Optimization/
├── data/
│   ├── raw/          # Original CSVs (train, test, stores, features)
│   └── processed/    # Engineered feature sets
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── features.py   # Feature engineering pipeline
│   ├── train.py      # Model training (XGBoost, SARIMA)
│   └── evaluate.py   # WMAE metric, cross-validation, plotting
├── reports/          # Saved figures and summaries
├── requirements.txt
└── README.md
```
