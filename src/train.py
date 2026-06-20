import pandas as pd
import numpy as np
from xgboost import XGBRegressor

def train_xgboost(X_train, y_train):
    """Train XGBoost regressor with good hyperparameters."""
    model = XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    model.fit(X_train, y_train, verbose=False)
    return model

def train_sarima(series):
    """Train SARIMA(1,1,1)(1,1,1,52) on a single store-dept series."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    model = SARIMAX(
        series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 52),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    result = model.fit(disp=False, maxiter=50)
    return result

def get_feature_importance(model, feature_names):
    """Return sorted feature importance dataframe."""
    importances = model.feature_importances_
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).reset_index(drop=True)
    return df
