"""
Data utility functions for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import warnings
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def map_state_to_zone(state_name: str, zone_mapping: Dict[str, List[str]]) -> str:
    """
    Map Nigerian state to geopolitical zone
    
    Args:
        state_name: Name of the state
        zone_mapping: Dictionary mapping zones to states
        
    Returns:
        Zone name or 'Unknown' if not found
    """
    for zone, states in zone_mapping.items():
        if state_name in states:
            return zone
    return 'Unknown'

def clean_state_names(df: pd.DataFrame, state_col: str = 'adm1_name') -> pd.DataFrame:
    """
    Clean and standardize state names
    
    Args:
        df: DataFrame with state names
        state_col: Column name containing state names
        
    Returns:
        DataFrame with cleaned state names
    """
    df = df.copy()
    
    # Common state name variations and corrections
    state_corrections = {
        'Federal Capital Territory': 'FCT',
        'FCT Abuja': 'FCT',
        'Abuja': 'FCT',
        'Akwa Ibom State': 'Akwa Ibom',
        'Cross River State': 'Cross River',
        'Rivers State': 'Rivers',
        'Bayelsa State': 'Bayelsa',
        'Delta State': 'Delta',
        'Edo State': 'Edo',
        'Lagos State': 'Lagos',
        'Ogun State': 'Ogun',
        'Ondo State': 'Ondo',
        'Osun State': 'Osun',
        'Oyo State': 'Oyo',
        'Ekiti State': 'Ekiti',
        'Kwara State': 'Kwara',
        'Kogi State': 'Kogi',
        'Benue State': 'Benue',
        'Nasarawa State': 'Nasarawa',
        'Niger State': 'Niger',
        'Plateau State': 'Plateau',
        'Kaduna State': 'Kaduna',
        'Kano State': 'Kano',
        'Katsina State': 'Katsina',
        'Kebbi State': 'Kebbi',
        'Sokoto State': 'Sokoto',
        'Zamfara State': 'Zamfara',
        'Jigawa State': 'Jigawa',
        'Bauchi State': 'Bauchi',
        'Borno State': 'Borno',
        'Yobe State': 'Yobe',
        'Adamawa State': 'Adamawa',
        'Taraba State': 'Taraba',
        'Gombe State': 'Gombe',
        'Abia State': 'Abia',
        'Anambra State': 'Anambra',
        'Ebonyi State': 'Ebonyi',
        'Enugu State': 'Enugu',
        'Imo State': 'Imo'
    }
    
    df[state_col] = df[state_col].replace(state_corrections)
    return df

def calculate_zone_prices(df: pd.DataFrame, 
                         price_cols: List[str] = ['c_rice', 'o_rice', 'h_rice', 'l_rice'],
                         weight_col: Optional[str] = None) -> pd.DataFrame:
    """
    Calculate zone-level prices using weighted averages
    
    Args:
        df: DataFrame with price data
        price_cols: List of price columns to aggregate
        weight_col: Column to use for weighting (if None, uses simple mean)
        
    Returns:
        DataFrame with zone-level aggregated prices
    """
    if weight_col and weight_col in df.columns:
        # Weighted average
        agg_dict = {col: lambda x: np.average(x, weights=df.loc[x.index, weight_col]) 
                   for col in price_cols}
        agg_dict.update({
            'trust_rice': 'mean',
            'data_coverage': 'mean'
        })
    else:
        # Simple mean
        agg_dict = {col: 'mean' for col in price_cols}
        agg_dict.update({
            'trust_rice': 'mean',
            'data_coverage': 'mean'
        })
    
    zone_prices = df.groupby(['zone', 'price_date']).agg(agg_dict).reset_index()
    return zone_prices

def detect_outliers_iqr(data: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """
    Detect outliers using Interquartile Range method
    
    Args:
        data: Pandas Series
        multiplier: IQR multiplier for outlier detection
        
    Returns:
        Boolean Series indicating outliers
    """
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    return (data < lower_bound) | (data > upper_bound)

def detect_outliers_zscore(data: pd.Series, threshold: float = 3) -> pd.Series:
    """
    Detect outliers using Z-score method
    
    Args:
        data: Pandas Series
        threshold: Z-score threshold for outlier detection
        
    Returns:
        Boolean Series indicating outliers
    """
    z_scores = np.abs((data - data.mean()) / data.std())
    return z_scores > threshold

def handle_missing_values(df: pd.DataFrame,
                         method: str = 'interpolate',
                         **kwargs) -> pd.DataFrame:
    """
    Handle missing values in time series data

    Args:
        df: DataFrame with time series data
        method: Method to use ('interpolate', 'forward_fill', 'backward_fill', 'drop')
        **kwargs: Additional arguments for the method

    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()

    if method == 'interpolate':
        df = df.interpolate(**kwargs)
    elif method == 'forward_fill':
        df = df.ffill(**kwargs)
    elif method == 'backward_fill':
        df = df.bfill(**kwargs)
    elif method == 'drop':
        df = df.dropna(**kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")

    return df

def create_temporal_features(df: pd.DataFrame, 
                           date_col: str = 'price_date') -> pd.DataFrame:
    """
    Create temporal features from date column
    
    Args:
        df: DataFrame with date column
        date_col: Name of the date column
        
    Returns:
        DataFrame with additional temporal features
    """
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    
    df['year'] = df[date_col].dt.year
    df['month'] = df[date_col].dt.month
    df['quarter'] = df[date_col].dt.quarter
    df['day_of_year'] = df[date_col].dt.dayofyear
    df['week_of_year'] = df[date_col].dt.isocalendar().week
    df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
    df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
    df['is_quarter_start'] = df[date_col].dt.is_quarter_start.astype(int)
    df['is_quarter_end'] = df[date_col].dt.is_quarter_end.astype(int)
    
    return df

def create_lag_features(df: pd.DataFrame, 
                       value_cols: List[str],
                       lags: List[int],
                       group_col: Optional[str] = None) -> pd.DataFrame:
    """
    Create lagged features for time series data
    
    Args:
        df: DataFrame with time series data
        value_cols: Columns to create lags for
        lags: List of lag periods
        group_col: Column to group by (for panel data)
        
    Returns:
        DataFrame with lagged features
    """
    df = df.copy()
    df = df.sort_values(['price_date'] + ([group_col] if group_col else []))
    
    for col in value_cols:
        for lag in lags:
            if group_col:
                df[f'{col}_lag_{lag}'] = df.groupby(group_col)[col].shift(lag)
            else:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
    
    return df

def create_rolling_features(df: pd.DataFrame,
                          value_cols: List[str],
                          windows: List[int],
                          group_col: Optional[str] = None) -> pd.DataFrame:
    """
    Create rolling window features
    
    Args:
        df: DataFrame with time series data
        value_cols: Columns to create rolling features for
        windows: List of window sizes
        group_col: Column to group by (for panel data)
        
    Returns:
        DataFrame with rolling features
    """
    df = df.copy()
    df = df.sort_values(['price_date'] + ([group_col] if group_col else []))
    
    for col in value_cols:
        for window in windows:
            if group_col:
                df[f'{col}_ma_{window}'] = df.groupby(group_col)[col].rolling(window).mean().values
                df[f'{col}_std_{window}'] = df.groupby(group_col)[col].rolling(window).std().values
            else:
                df[f'{col}_ma_{window}'] = df[col].rolling(window).mean()
                df[f'{col}_std_{window}'] = df[col].rolling(window).std()
    
    return df

def validate_data_quality(df: pd.DataFrame,
                         required_cols: List[str],
                         min_trust_score: float = 0.7) -> Dict[str, any]:
    """
    Validate data quality and return summary statistics

    Args:
        df: DataFrame to validate
        required_cols: List of required columns
        min_trust_score: Minimum trust score threshold

    Returns:
        Dictionary with validation results
    """
    if df.empty:
        logger.warning("Empty DataFrame provided for validation")
        return {'error': 'Empty DataFrame'}

    results = {}

    # Check required columns
    missing_cols = [col for col in required_cols if col not in df.columns]
    results['missing_columns'] = missing_cols

    if missing_cols:
        logger.warning(f"Missing required columns: {missing_cols}")

    # Check data completeness
    results['total_rows'] = len(df)
    results['missing_values'] = df.isnull().sum().to_dict()

    # Check trust scores if available
    if 'trust_rice' in df.columns:
        low_trust = df['trust_rice'] < min_trust_score
        results['low_trust_rows'] = int(low_trust.sum())
        results['low_trust_percentage'] = float((low_trust.sum() / len(df)) * 100)

    # Check date range
    if 'price_date' in df.columns:
        try:
            date_col = pd.to_datetime(df['price_date'])
            results['date_range'] = {
                'start': str(date_col.min()),
                'end': str(date_col.max()),
                'span_days': int((date_col.max() - date_col.min()).days)
            }
        except Exception as e:
            logger.error(f"Error processing date column: {e}")
            results['date_range'] = {'error': str(e)}

    return results

