# Supply Chain Demand Forecasting

## Overview

This project develops a machine learning-based demand forecasting pipeline using Walmart retail sales data to predict weekly sales across store-department combinations. The solution combines exploratory data analysis, feature engineering, and forecasting models to capture seasonality, holiday effects, and external economic influences on demand.

The objective is to improve inventory planning, reduce stockouts, and support data-driven supply chain decisions.

---

## Business Problem

Accurate demand forecasting is critical for retailers to:

- Optimize inventory levels
- Reduce excess inventory and holding costs
- Prevent stockouts during high-demand periods
- Improve replenishment planning
- Support promotional and seasonal sales strategies

This project forecasts weekly sales using historical sales records, store information, promotional markdowns, and macroeconomic indicators.

---

## Dataset

The dataset contains:

- Historical weekly sales records
- Store metadata (Store Type, Store Size)
- Holiday information
- Promotional markdown data
- Economic indicators such as CPI, Fuel Price, Temperature, and Unemployment

Data files:

- `train.csv`
- `stores.csv`
- `features.csv`

---

## Exploratory Data Analysis

Performed comprehensive exploratory data analysis to understand:

- Weekly sales distribution
- Store-level sales performance
- Holiday impact on demand
- Seasonal demand patterns
- Correlation between sales and external factors
- Promotional markdown effectiveness

### Key Findings

- Holiday weeks generate significantly higher sales volumes.
- Type A stores contribute the largest share of revenue.
- Strong seasonal demand patterns exist during November–December.
- Promotional markdowns positively influence sales performance.
- Demand behavior varies significantly across stores and departments.

---

## Feature Engineering

Created time-series forecasting features including:

### Lag Features

- Lag 1 Week
- Lag 2 Weeks
- Lag 4 Weeks
- Lag 52 Weeks

### Rolling Statistics

- 4-Week Rolling Mean
- 4-Week Rolling Standard Deviation

### Additional Features

- Holiday Indicators
- Store Metadata
- Economic Indicators
- Promotional Markdowns

---

## Modeling Approach

### XGBoost Regressor

Primary forecasting model used for demand prediction due to its ability to:

- Capture nonlinear relationships
- Handle structured tabular data effectively
- Model complex feature interactions
- Deliver strong predictive performance

### SARIMA

Used as a classical time-series forecasting baseline for comparison.

---

## Model Evaluation

### TimeSeriesSplit Cross Validation

Used to preserve chronological ordering and prevent data leakage during model validation.

### Evaluation Metric

**Weighted Mean Absolute Error (WMAE)**

Chosen to assign greater importance to forecasting accuracy during holiday periods where prediction errors have higher business impact.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Statsmodels
- Matplotlib
- Seaborn

---

## Project Structure

```text
├── data
├── notebooks
├── reports
├── src
├── requirements.txt
└── README.md
```

---

## Future Improvements

- Streamlit dashboard deployment
- SHAP-based model explainability
- Automated forecasting pipeline
- Real-time inventory monitoring integration
- Advanced ensemble forecasting models

---

## Results

The project demonstrates how machine learning and time-series forecasting techniques can be leveraged to improve retail demand prediction, enabling more efficient inventory planning and supply chain decision-making.
