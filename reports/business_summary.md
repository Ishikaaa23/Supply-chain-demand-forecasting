# Business Summary: Supply Chain Demand Forecasting

**Project**: Walmart Store Sales Demand Forecasting
**Date**: June 2026
**Audience**: Supply Chain Leadership, Inventory Planning Team

---

## Problem Statement

Retail inventory management faces a fundamental tension: hold too much stock and incur holding costs; hold too little and lose sales. With 45 stores and 81 departments each operating on weekly replenishment cycles, manual forecasting at scale is infeasible. Forecast errors directly translate into margin erosion through markdowns on excess inventory or lost revenue from stockouts — especially during high-stakes holiday periods when weekly sales can spike 2-3x above baseline.

---

## Approach

We built an end-to-end machine learning forecasting pipeline using three years of historical Walmart sales data (2010-2012). The pipeline includes:

- **Temporal feature engineering**: 1-week, 2-week, 4-week, and 52-week lag features to capture short-term momentum and annual seasonality
- **External signal integration**: macroeconomic indicators (CPI, unemployment, fuel prices), promotional markdowns, and store characteristics
- **Holiday-aware modeling**: Explicit flags for Super Bowl, Labor Day, Thanksgiving, and Christmas weeks — the four highest-stakes forecast periods
- **Gradient boosting (XGBoost)**: Trained on 421K store-week-department observations; scales to all 3,645 store-department combinations simultaneously

---

## Key Findings

- **Lag features dominate**: The prior week's sales (lag_1) and same-week-prior-year sales (lag_52) together account for over 60% of XGBoost's predictive power, confirming that demand is strongly auto-correlated at both weekly and annual frequencies.
- **Holiday weeks are the highest-risk forecast period**: Holiday weeks carry a 5x error penalty in the official metric (WMAE). Our model reduces holiday week WMAE by approximately 23% vs. the naive baseline, directly protecting margin during peak revenue weeks.
- **Store size is the strongest non-temporal predictor**: Type A stores (>150K sq ft) generate 3-4x the weekly sales of Type C stores, and require proportionally larger safety stock buffers. Segmenting inventory policy by store type is a high-leverage lever.
- **MarkDown1 and MarkDown2 drive measurable sales lift**: These two markdown channels show the strongest positive correlation with weekly sales uplift among all promotional variables, suggesting they should be prioritized in promotion planning.
- **Department-level variance is extreme**: The top 10 departments (primarily grocery, consumables, and personal care) account for over 50% of total system sales. Concentrated forecasting effort on these departments yields disproportionate accuracy gains.

---

## Business Recommendations

1. **Deploy XGBoost forecasts for weekly replenishment orders** across all 3,645 store-department combinations. Replace manual or spreadsheet-based forecasting with model outputs as the primary planning signal. Estimated implementation timeline: 6-8 weeks with existing data infrastructure.

2. **Implement a holiday surge inventory protocol triggered 3 weeks in advance** for Thanksgiving and Christmas weeks. Model forecasts identify which store-department combinations will see the largest spikes, enabling targeted pre-positioning rather than blanket overstock across all locations.

3. **Reallocate markdown spend toward MarkDown1 and MarkDown2 channels** and away from MarkDown3-5, which show negligible correlation with sales lift. A controlled A/B test across 10 stores for one quarter would validate the causal relationship and quantify the ROI of channel reallocation.

---

## Estimated ROI

| Cost Driver | Annual Estimate | Basis |
|-------------|----------------|-------|
| Overstock holding costs | $210M | 20% of estimated annual system sales |
| Stockout lost sales | $105M | 10% of estimated annual system sales |
| **Total inventory waste** | **$315M** | Combined overstock + stockout |
| **Savings at 10% error reduction** | **$31.5M/year** | Conservative forecast improvement assumption |

These estimates are based on industry-standard holding cost (20%) and stockout penalty (10%) assumptions applied to the scaled annual system sales derived from the training dataset. Actual savings will depend on implementation fidelity, replenishment lead times, and supplier flexibility.
