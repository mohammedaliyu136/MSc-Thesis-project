"""
Evaluation utilities for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics

    Args:
        y_true: True values
        y_pred: Predicted values

    Returns:
        Dictionary of metrics
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")

    if len(y_true) == 0:
        logger.warning("Empty arrays provided to calculate_metrics")
        return {}

    metrics = {}

    try:
        # Basic metrics
        metrics['mse'] = float(mean_squared_error(y_true, y_pred))
        metrics['rmse'] = float(np.sqrt(metrics['mse']))
        metrics['mae'] = float(mean_absolute_error(y_true, y_pred))
        metrics['r2'] = float(r2_score(y_true, y_pred))

        # Percentage metrics (handle division by zero)
        with np.errstate(divide='ignore', invalid='ignore'):
            mape_values = np.abs((y_true - y_pred) / y_true)
            mape_values = mape_values[np.isfinite(mape_values)]
            metrics['mape'] = float(np.mean(mape_values) * 100) if len(mape_values) > 0 else np.inf

            smape_values = 2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))
            smape_values = smape_values[np.isfinite(smape_values)]
            metrics['smape'] = float(np.mean(smape_values) * 100) if len(smape_values) > 0 else np.inf

        # Directional accuracy
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            metrics['directional_accuracy'] = float(np.mean(true_direction == pred_direction) * 100)

        # Theil's U statistic
        if len(y_true) > 1:
            mse_naive = np.mean((y_true[1:] - y_true[:-1]) ** 2)
            metrics['theil_u'] = float(np.sqrt(metrics['mse'] / mse_naive)) if mse_naive > 0 else np.inf
        else:
            metrics['theil_u'] = np.inf

    except Exception as e:
        logger.error(f"Error calculating metrics: {e}")
        metrics['error'] = str(e)

    return metrics

def evaluate_by_zone(y_true: pd.Series, y_pred: pd.Series, 
                    zones: pd.Series) -> pd.DataFrame:
    """
    Evaluate model performance by zone
    
    Args:
        y_true: True values
        y_pred: Predicted values
        zones: Zone labels
        
    Returns:
        DataFrame with metrics by zone
    """
    results = []
    
    for zone in zones.unique():
        mask = zones == zone
        zone_true = y_true[mask]
        zone_pred = y_pred[mask]
        
        if len(zone_true) > 0:
            metrics = calculate_metrics(zone_true.values, zone_pred.values)
            metrics['zone'] = zone
            metrics['n_observations'] = len(zone_true)
            results.append(metrics)
    
    return pd.DataFrame(results)

def evaluate_by_time_period(y_true: pd.Series, y_pred: pd.Series, 
                           dates: pd.Series, 
                           periods: Dict[str, Tuple[str, str]]) -> pd.DataFrame:
    """
    Evaluate model performance by time period
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Date series
        periods: Dictionary of period names and (start_date, end_date) tuples
        
    Returns:
        DataFrame with metrics by time period
    """
    results = []
    dates = pd.to_datetime(dates)
    
    for period_name, (start_date, end_date) in periods.items():
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        mask = (dates >= start_date) & (dates <= end_date)
        period_true = y_true[mask]
        period_pred = y_pred[mask]
        
        if len(period_true) > 0:
            metrics = calculate_metrics(period_true.values, period_pred.values)
            metrics['period'] = period_name
            metrics['n_observations'] = len(period_true)
            results.append(metrics)
    
    return pd.DataFrame(results)

def compare_models(model_results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Compare multiple models
    
    Args:
        model_results: Dictionary with model names and their metrics
        
    Returns:
        DataFrame with model comparison
    """
    comparison_data = []
    
    for model_name, metrics in model_results.items():
        row = {'model': model_name}
        row.update(metrics)
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)

def statistical_significance_test(y_true: np.ndarray, 
                                pred1: np.ndarray, 
                                pred2: np.ndarray) -> Dict[str, float]:
    """
    Perform Diebold-Mariano test for statistical significance
    
    Args:
        y_true: True values
        pred1: Predictions from model 1
        pred2: Predictions from model 2
        
    Returns:
        Dictionary with test results
    """
    # Calculate errors
    e1 = y_true - pred1
    e2 = y_true - pred2
    
    # Calculate loss differential
    d = e1**2 - e2**2
    
    # Diebold-Mariano test
    n = len(d)
    d_mean = np.mean(d)
    d_var = np.var(d, ddof=1)
    
    if d_var > 0:
        dm_stat = d_mean / np.sqrt(d_var / n)
        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    else:
        dm_stat = 0
        p_value = 1.0
    
    return {
        'dm_statistic': dm_stat,
        'p_value': p_value,
        'significant': p_value < 0.05
    }

def plot_predictions(y_true: pd.Series, y_pred: pd.Series, 
                    dates: pd.Series, 
                    title: str = "Predictions vs Actual",
                    zones: Optional[pd.Series] = None) -> None:
    """
    Plot predictions against actual values
    
    Args:
        y_true: True values
        y_pred: Predicted values
        dates: Date series
        title: Plot title
        zones: Zone labels for subplotting
    """
    if zones is not None and zones.nunique() > 1:
        # Plot by zone
        n_zones = zones.nunique()
        fig, axes = plt.subplots(n_zones, 1, figsize=(15, 4 * n_zones))
        if n_zones == 1:
            axes = [axes]
        
        for i, zone in enumerate(zones.unique()):
            mask = zones == zone
            zone_dates = dates[mask]
            zone_true = y_true[mask]
            zone_pred = y_pred[mask]
            
            axes[i].plot(zone_dates, zone_true, label='Actual', linewidth=2)
            axes[i].plot(zone_dates, zone_pred, label='Predicted', linewidth=2, alpha=0.8)
            axes[i].set_title(f'{zone} - {title}')
            axes[i].set_xlabel('Date')
            axes[i].set_ylabel('Rice Price (NGN)')
            axes[i].legend()
            axes[i].tick_params(axis='x', rotation=45)
    else:
        # Single plot
        plt.figure(figsize=(15, 8))
        plt.plot(dates, y_true, label='Actual', linewidth=2)
        plt.plot(dates, y_pred, label='Predicted', linewidth=2, alpha=0.8)
        plt.title(title)
        plt.xlabel('Date')
        plt.ylabel('Rice Price (NGN)')
        plt.legend()
        plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.show()

def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, 
                  title: str = "Residuals Plot") -> None:
    """
    Plot residual analysis
    
    Args:
        y_true: True values
        y_pred: Predicted values
        title: Plot title
    """
    residuals = y_true - y_pred
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Residuals vs Fitted
    axes[0, 0].scatter(y_pred, residuals, alpha=0.6)
    axes[0, 0].axhline(y=0, color='r', linestyle='--')
    axes[0, 0].set_xlabel('Fitted Values')
    axes[0, 0].set_ylabel('Residuals')
    axes[0, 0].set_title('Residuals vs Fitted')
    
    # Q-Q Plot
    stats.probplot(residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Q-Q Plot')
    
    # Histogram of residuals
    axes[1, 0].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Residuals')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Residuals')
    
    # Residuals over time (if sequential)
    axes[1, 1].plot(residuals, alpha=0.7)
    axes[1, 1].axhline(y=0, color='r', linestyle='--')
    axes[1, 1].set_xlabel('Observation')
    axes[1, 1].set_ylabel('Residuals')
    axes[1, 1].set_title('Residuals Over Time')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def create_evaluation_report(y_true: pd.Series, y_pred: pd.Series, 
                           zones: pd.Series, 
                           dates: pd.Series) -> Dict[str, any]:
    """
    Create comprehensive evaluation report
    
    Args:
        y_true: True values
        y_pred: Predicted values
        zones: Zone labels
        dates: Date series
        
    Returns:
        Dictionary with comprehensive evaluation results
    """
    report = {}
    
    # Overall metrics
    report['overall_metrics'] = calculate_metrics(y_true.values, y_pred.values)
    
    # Metrics by zone
    report['zone_metrics'] = evaluate_by_zone(y_true, y_pred, zones)
    
    # Time period analysis
    periods = {
        'Stable Period (2007-2019)': ('2007-01-01', '2019-12-31'),
        'Volatile Period (2020-2024)': ('2020-01-01', '2024-12-31')
    }
    report['period_metrics'] = evaluate_by_time_period(y_true, y_pred, dates, periods)
    
    # Zone performance ranking
    zone_rmse = report['zone_metrics'].set_index('zone')['rmse'].sort_values()
    report['zone_ranking'] = zone_rmse
    
    # Best and worst performing zones
    report['best_zone'] = zone_rmse.index[0]
    report['worst_zone'] = zone_rmse.index[-1]
    
    return report

def save_evaluation_results(results: Dict[str, any],
                          output_dir: str) -> None:
    """
    Save evaluation results to files

    Args:
        results: Evaluation results dictionary
        output_dir: Output directory path
    """
    try:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save overall metrics
        if 'overall_metrics' in results and results['overall_metrics']:
            overall_df = pd.DataFrame([results['overall_metrics']])
            overall_df.to_csv(output_path / 'overall_metrics.csv', index=False)
            logger.info("Overall metrics saved")

        # Save zone metrics
        if 'zone_metrics' in results and not results['zone_metrics'].empty:
            results['zone_metrics'].to_csv(output_path / 'zone_metrics.csv', index=False)
            logger.info("Zone metrics saved")

        # Save period metrics
        if 'period_metrics' in results and not results['period_metrics'].empty:
            results['period_metrics'].to_csv(output_path / 'period_metrics.csv', index=False)
            logger.info("Period metrics saved")

        # Save zone ranking
        if 'zone_ranking' in results and len(results['zone_ranking']) > 0:
            results['zone_ranking'].to_csv(output_path / 'zone_ranking.csv')
            logger.info("Zone ranking saved")

        logger.info(f"Evaluation results saved to {output_path}")

    except Exception as e:
        logger.error(f"Error saving evaluation results: {e}")
        raise

