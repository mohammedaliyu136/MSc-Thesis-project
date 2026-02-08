"""
ARIMA model implementation for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings
from pathlib import Path
import sys
import pickle

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.config import *
from src.utils.evaluation import *

# Suppress warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    from statsmodels.stats.diagnostic import acorr_ljungbox
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("Warning: statsmodels not available. ARIMA functionality disabled.")

try:
    from pmdarima import auto_arima
    AUTO_ARIMA_AVAILABLE = True
except ImportError:
    AUTO_ARIMA_AVAILABLE = False
    print("Warning: pmdarima not available. Auto-ARIMA functionality disabled.")

class ARIMAModel:
    """
    ARIMA model class for individual zone forecasting
    """
    
    def __init__(self, zone: str, order: Tuple[int, int, int] = None, 
                 seasonal_order: Tuple[int, int, int, int] = None,
                 use_auto_arima: bool = True):
        """
        Initialize ARIMA model
        
        Args:
            zone: Zone name
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal ARIMA order (P, D, Q, s)
            use_auto_arima: Whether to use auto-ARIMA for parameter selection
        """
        self.zone = zone
        self.order = order
        self.seasonal_order = seasonal_order
        self.use_auto_arima = use_auto_arima
        self.model = None
        self.fitted_model = None
        self.is_fitted = False
        
    def check_stationarity(self, series: pd.Series, 
                          significance_level: float = 0.05) -> Dict[str, any]:
        """
        Check stationarity using Augmented Dickey-Fuller test
        
        Args:
            series: Time series data
            significance_level: Significance level for the test
            
        Returns:
            Dictionary with test results
        """
        result = adfuller(series.dropna())
        
        return {
            'adf_statistic': result[0],
            'p_value': result[1],
            'critical_values': result[4],
            'is_stationary': result[1] < significance_level,
            'interpretation': 'Stationary' if result[1] < significance_level else 'Non-stationary'
        }
    
    def make_stationary(self, series: pd.Series, 
                       max_diff: int = 2) -> Tuple[pd.Series, int]:
        """
        Make series stationary through differencing
        
        Args:
            series: Time series data
            max_diff: Maximum number of differences to apply
            
        Returns:
            Tuple of (stationary_series, number_of_differences)
        """
        diff_count = 0
        current_series = series.copy()
        
        for i in range(max_diff + 1):
            if i == 0:
                test_series = current_series
            else:
                test_series = current_series.diff(i).dropna()
            
            if len(test_series) > 0:
                stationarity = self.check_stationarity(test_series)
                if stationarity['is_stationary']:
                    return test_series, i
                diff_count = i
        
        return current_series.diff(max_diff).dropna(), max_diff
    
    def find_optimal_order(self, series: pd.Series, 
                          max_p: int = 5, max_d: int = 2, max_q: int = 5,
                          seasonal: bool = True, max_P: int = 2, max_D: int = 1, max_Q: int = 2) -> Tuple[Tuple, Tuple]:
        """
        Find optimal ARIMA order using auto-ARIMA or grid search
        
        Args:
            series: Time series data
            max_p, max_d, max_q: Maximum values for ARIMA parameters
            seasonal: Whether to include seasonal components
            max_P, max_D, max_Q: Maximum values for seasonal parameters
            
        Returns:
            Tuple of (order, seasonal_order)
        """
        if self.use_auto_arima and AUTO_ARIMA_AVAILABLE:
            try:
                model = auto_arima(
                    series, 
                    max_p=max_p, max_d=max_d, max_q=max_q,
                    seasonal=seasonal, 
                    max_P=max_P, max_D=max_D, max_Q=max_Q,
                    m=12,  # Monthly data
                    stepwise=True,
                    suppress_warnings=True,
                    error_action='ignore'
                )
                return model.order, model.seasonal_order
            except Exception as e:
                print(f"Auto-ARIMA failed for {self.zone}: {e}")
                print("Falling back to manual parameter selection...")
        
        # Manual parameter selection using AIC
        best_aic = np.inf
        best_order = (1, 1, 1)
        best_seasonal_order = (1, 1, 1, 12)
        
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        if seasonal:
                            for P in range(max_P + 1):
                                for D in range(max_D + 1):
                                    for Q in range(max_Q + 1):
                                        try:
                                            model = SARIMAX(
                                                series, 
                                                order=(p, d, q),
                                                seasonal_order=(P, D, Q, 12)
                                            )
                                            fitted_model = model.fit(disp=False)
                                            if fitted_model.aic < best_aic:
                                                best_aic = fitted_model.aic
                                                best_order = (p, d, q)
                                                best_seasonal_order = (P, D, Q, 12)
                                        except:
                                            continue
                        else:
                            try:
                                model = ARIMA(series, order=(p, d, q))
                                fitted_model = model.fit()
                                if fitted_model.aic < best_aic:
                                    best_aic = fitted_model.aic
                                    best_order = (p, d, q)
                                    best_seasonal_order = None
                            except:
                                continue
                    except:
                        continue
        
        return best_order, best_seasonal_order
    
    def fit(self, series: pd.Series, exog: Optional[pd.DataFrame] = None) -> None:
        """
        Fit ARIMA model to data

        Args:
            series: Time series data
            exog: Exogenous variables (optional)
        """
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels is required for ARIMA modeling")

        if series.empty or len(series) < 10:
            raise ValueError(f"Insufficient data for {self.zone}: {len(series)} observations")

        print(f"Fitting ARIMA model for {self.zone}...")

        # Find optimal order if not specified
        if self.order is None or self.seasonal_order is None:
            try:
                self.order, self.seasonal_order = self.find_optimal_order(series)
                print(f"Optimal order for {self.zone}: {self.order}, {self.seasonal_order}")
            except Exception as e:
                print(f"Failed to find optimal order for {self.zone}, using default: {e}")
                self.order = (1, 1, 1)
                self.seasonal_order = (1, 1, 1, 12)

        # Fit model
        try:
            if self.seasonal_order is not None:
                self.model = SARIMAX(
                    series,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    exog=exog,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )
            else:
                self.model = ARIMA(
                    series,
                    order=self.order,
                    exog=exog,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                )

            self.fitted_model = self.model.fit(disp=False, method_kwargs={'warn_convergence': False})
            self.is_fitted = True
            print(f"ARIMA model fitted successfully for {self.zone}")

        except Exception as e:
            print(f"Error fitting ARIMA model for {self.zone}: {e}")
            # Try with simpler model
            try:
                print(f"Attempting to fit simpler ARIMA(1,1,1) model for {self.zone}...")
                self.model = ARIMA(series, order=(1, 1, 1))
                self.fitted_model = self.model.fit(disp=False)
                self.is_fitted = True
                print(f"Simple ARIMA model fitted for {self.zone}")
            except Exception as e2:
                print(f"Failed to fit any ARIMA model for {self.zone}: {e2}")
                self.is_fitted = False
                raise e2
    
    def predict(self, steps: int, exog: Optional[pd.DataFrame] = None) -> np.ndarray:
        """
        Make predictions

        Args:
            steps: Number of steps ahead to predict
            exog: Exogenous variables for prediction

        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        try:
            forecast = self.fitted_model.forecast(steps=steps, exog=exog)
            return np.array(forecast)
        except Exception as e:
            print(f"Error making predictions for {self.zone}: {e}")
            # Return simple naive forecast as fallback
            last_value = self.fitted_model.fittedvalues.iloc[-1] if len(self.fitted_model.fittedvalues) > 0 else 0
            return np.full(steps, last_value)
    
    def get_forecast_intervals(self, steps: int, 
                              exog: Optional[pd.DataFrame] = None,
                              alpha: float = 0.05) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get forecast with confidence intervals
        
        Args:
            steps: Number of steps ahead to predict
            exog: Exogenous variables for prediction
            alpha: Significance level for confidence intervals
            
        Returns:
            Tuple of (forecast, lower_bound, upper_bound)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        forecast_result = self.fitted_model.get_forecast(steps=steps, exog=exog)
        forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int()
        
        return forecast, conf_int.iloc[:, 0], conf_int.iloc[:, 1]
    
    def get_model_summary(self) -> str:
        """
        Get model summary
        
        Returns:
            Model summary string
        """
        if not self.is_fitted:
            return "Model not fitted"
        
        return str(self.fitted_model.summary())
    
    def get_diagnostics(self) -> Dict[str, any]:
        """
        Get model diagnostics
        
        Returns:
            Dictionary with diagnostic results
        """
        if not self.is_fitted:
            return {}
        
        diagnostics = {}
        
        # Residuals
        residuals = self.fitted_model.resid
        
        # Ljung-Box test for residual autocorrelation
        try:
            ljung_box = acorr_ljungbox(residuals, lags=10, return_df=True)
            diagnostics['ljung_box_pvalue'] = ljung_box['lb_pvalue'].iloc[-1]
            diagnostics['residual_autocorr'] = diagnostics['ljung_box_pvalue'] > 0.05
        except:
            diagnostics['residual_autocorr'] = None
        
        # AIC and BIC
        diagnostics['aic'] = self.fitted_model.aic
        diagnostics['bic'] = self.fitted_model.bic
        
        return diagnostics

class ARIMAEnsemble:
    """
    Ensemble of ARIMA models for all zones
    """
    
    def __init__(self, zones: List[str]):
        """
        Initialize ARIMA ensemble
        
        Args:
            zones: List of zone names
        """
        self.zones = zones
        self.models = {zone: ARIMAModel(zone) for zone in zones}
        self.is_fitted = False
        
    def fit_all(self, data: pd.DataFrame, 
                target_col: str = 'c_rice',
                exog_cols: Optional[List[str]] = None) -> None:
        """
        Fit ARIMA models for all zones
        
        Args:
            data: DataFrame with time series data
            target_col: Name of target column
            exog_cols: List of exogenous variable columns
        """
        print("Fitting ARIMA models for all zones...")
        
        for zone in self.zones:
            zone_data = data[data['zone'] == zone].copy()
            zone_data = zone_data.sort_values('price_date')
            
            if len(zone_data) < 24:  # Need at least 2 years of data
                print(f"Warning: Insufficient data for {zone} ({len(zone_data)} observations)")
                continue
            
            series = zone_data[target_col]
            exog = zone_data[exog_cols] if exog_cols else None
            
            try:
                self.models[zone].fit(series, exog)
            except Exception as e:
                print(f"Failed to fit model for {zone}: {e}")
                continue
        
        self.is_fitted = True
        print("ARIMA ensemble fitting completed")
    
    def predict_all(self, steps: int, 
                   exog_data: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, np.ndarray]:
        """
        Make predictions for all zones
        
        Args:
            steps: Number of steps ahead to predict
            exog_data: Dictionary with zone-specific exogenous data
            
        Returns:
            Dictionary with predictions for each zone
        """
        if not self.is_fitted:
            raise ValueError("Models must be fitted before making predictions")
        
        predictions = {}
        
        for zone in self.zones:
            if self.models[zone].is_fitted:
                exog = exog_data.get(zone) if exog_data else None
                try:
                    predictions[zone] = self.models[zone].predict(steps, exog)
                except Exception as e:
                    print(f"Error predicting for {zone}: {e}")
                    predictions[zone] = None
        
        return predictions
    
    def get_ensemble_forecast(self, steps: int, 
                             exog_data: Optional[Dict[str, pd.DataFrame]] = None,
                             method: str = 'mean') -> np.ndarray:
        """
        Get ensemble forecast
        
        Args:
            steps: Number of steps ahead to predict
            exog_data: Dictionary with zone-specific exogenous data
            method: Ensemble method ('mean', 'median', 'weighted')
            
        Returns:
            Ensemble forecast
        """
        predictions = self.predict_all(steps, exog_data)
        
        # Filter out None predictions
        valid_predictions = {k: v for k, v in predictions.items() if v is not None}
        
        if not valid_predictions:
            raise ValueError("No valid predictions available")
        
        # Convert to array
        pred_array = np.array(list(valid_predictions.values()))
        
        if method == 'mean':
            return np.mean(pred_array, axis=0)
        elif method == 'median':
            return np.median(pred_array, axis=0)
        elif method == 'weighted':
            # Equal weights for now - can be improved with performance-based weights
            weights = np.ones(len(valid_predictions)) / len(valid_predictions)
            return np.average(pred_array, axis=0, weights=weights)
        else:
            raise ValueError(f"Unknown ensemble method: {method}")
    
    def save_models(self, output_dir: str) -> None:
        """
        Save fitted models
        
        Args:
            output_dir: Output directory path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for zone, model in self.models.items():
            if model.is_fitted:
                model_path = output_path / f'arima_model_{zone}.pkl'
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
        
        print(f"ARIMA models saved to {output_path}")
    
    def load_models(self, model_dir: str) -> None:
        """
        Load fitted models
        
        Args:
            model_dir: Directory containing saved models
        """
        model_path = Path(model_dir)
        
        for zone in self.zones:
            model_file = model_path / f'arima_model_{zone}.pkl'
            if model_file.exists():
                with open(model_file, 'rb') as f:
                    self.models[zone] = pickle.load(f)
        
        self.is_fitted = True
        print(f"ARIMA models loaded from {model_path}")

def main():
    """
    Main function to demonstrate ARIMA model usage
    """
    # This would be called from the main analysis pipeline
    pass

if __name__ == "__main__":
    main()

