import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

def load_data(data_dir):
    """Load and merge train, stores, and features CSVs."""
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'), parse_dates=['Date'])
    stores = pd.read_csv(os.path.join(data_dir, 'stores.csv'))
    features = pd.read_csv(os.path.join(data_dir, 'features.csv'), parse_dates=['Date'])
    
    df = train.merge(stores, on='Store', how='left')
    df = df.merge(features, on=['Store', 'Date', 'IsHoliday'], how='left')
    return df

def engineer_features(df):
    """Add engineered features to the dataframe."""
    df = df.copy()
    
    # Date features
    df['week'] = df['Date'].dt.isocalendar().week.astype(int)
    df['month'] = df['Date'].dt.month
    df['year'] = df['Date'].dt.year
    df['quarter'] = df['Date'].dt.quarter
    
    # Holiday flag
    df['is_holiday_week'] = df['IsHoliday'].astype(bool)
    
    # Markdown total
    markdown_cols = ['MarkDown1', 'MarkDown2', 'MarkDown3', 'MarkDown4', 'MarkDown5']
    for col in markdown_cols:
        if col not in df.columns:
            df[col] = 0
    df['markdown_total'] = df[markdown_cols].fillna(0).sum(axis=1)
    
    # Store type encoded
    le = LabelEncoder()
    df['store_type_encoded'] = le.fit_transform(df['Type'])
    
    # Sort for lag features
    df = df.sort_values(['Store', 'Dept', 'Date']).reset_index(drop=True)
    
    # Lag features per Store+Dept
    for lag in [1, 2, 4, 52]:
        df[f'lag_{lag}'] = df.groupby(['Store', 'Dept'])['Weekly_Sales'].shift(lag)
    
    # Rolling stats per Store+Dept
    df['rolling_mean_4'] = df.groupby(['Store', 'Dept'])['Weekly_Sales'].transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).mean()
    )
    df['rolling_std_4'] = df.groupby(['Store', 'Dept'])['Weekly_Sales'].transform(
        lambda x: x.shift(1).rolling(4, min_periods=1).std()
    )
    
    super_bowl_dates = pd.to_datetime(['2010-02-12', '2011-02-11', '2012-02-10'])
    labor_day_dates = pd.to_datetime(['2010-09-10', '2011-09-09', '2012-09-07'])
    thanksgiving_dates = pd.to_datetime(['2010-11-26', '2011-11-25', '2012-11-23'])
    christmas_dates = pd.to_datetime(['2010-12-31', '2011-12-30'])
    
    df['is_super_bowl'] = df['Date'].isin(super_bowl_dates).astype(int)
    df['is_labor_day'] = df['Date'].isin(labor_day_dates).astype(int)
    df['is_thanksgiving'] = df['Date'].isin(thanksgiving_dates).astype(int)
    df['is_christmas'] = df['Date'].isin(christmas_dates).astype(int)
    
    return df

def prepare_model_data(df):
    """Drop NaN lag rows, separate features and target, return X, y."""
    df = df.dropna(subset=['lag_1', 'lag_2', 'lag_4', 'lag_52']).copy()
    
    feature_cols = [
        'Store', 'Dept', 'week', 'month', 'year', 'quarter',
        'is_holiday_week', 'markdown_total', 'store_type_encoded',
        'lag_1', 'lag_2', 'lag_4', 'lag_52',
        'rolling_mean_4', 'rolling_std_4',
        'is_super_bowl', 'is_labor_day', 'is_thanksgiving', 'is_christmas',
        'Size', 'Temperature', 'Fuel_Price', 'CPI', 'Unemployment'
    ]
    
    available_cols = [c for c in feature_cols if c in df.columns]
    X = df[available_cols].fillna(0)
    y = df['Weekly_Sales']
    
    return X, y
