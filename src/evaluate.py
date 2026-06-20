import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
import os

def wmae(y_true, y_pred, is_holiday):
    """
    Weighted Mean Absolute Error.
    Holiday weeks have weight=5, non-holiday weeks weight=1.
    This is the official Walmart competition metric.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    is_holiday = np.array(is_holiday).astype(bool)
    
    weights = np.where(is_holiday, 5, 1)
    return np.sum(weights * np.abs(y_true - y_pred)) / np.sum(weights)

def cross_validate_model(model, X, y, n_splits=5):
    """Time-series cross-validation using TimeSeriesSplit."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        
        is_holiday = X_val.get('is_holiday_week', pd.Series(np.zeros(len(X_val)))).values
        score = wmae(y_val, y_pred, is_holiday)
        scores.append({'fold': fold + 1, 'wmae': score})
    
    return pd.DataFrame(scores)

def plot_predictions(y_true, y_pred, title, save_dir='reports'):
    """Plot actual vs predicted sales and save to reports/."""
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(np.array(y_true), label='Actual', alpha=0.7, linewidth=1.5)
    ax.plot(np.array(y_pred), label='Predicted', alpha=0.7, linewidth=1.5, linestyle='--')
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Time Index')
    ax.set_ylabel('Weekly Sales ($)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    filename = title.lower().replace(' ', '_').replace('/', '_') + '.png'
    filepath = os.path.join(save_dir, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    return filepath
