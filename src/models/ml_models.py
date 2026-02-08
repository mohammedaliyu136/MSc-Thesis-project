"""
Machine Learning models for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import warnings
from pathlib import Path
import sys
import pickle
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.config import *
from src.utils.evaluation import *

# Suppress warnings
warnings.filterwarnings('ignore')

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.feature_selection import SelectKBest, f_regression
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. XGBoost functionality disabled.")

class RandomForestModel:
    """
    Random Forest model for rice price forecasting
    """

    def __init__(self, zone: str, random_state: int = RANDOM_STATE):
        """
        Initialize Random Forest model

        Args:
            zone: Zone name
            random_state: Random state for reproducibility
        """
        self.zone = zone
        self.random_state = random_state
        self.model = RandomForestRegressor(random_state=random_state, n_jobs=-1)
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.feature_names = None
        self.is_fitted = False
        
    def prepare_features(self, data: pd.DataFrame, 
                        target_col: str = 'c_rice',
                        exclude_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features for training
        
        Args:
            data: DataFrame with features
            target_col: Name of target column
            exclude_cols: Columns to exclude from features
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        if exclude_cols is None:
            exclude_cols = ['price_date', 'zone', target_col, 'date']
        
        # Select feature columns
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        
        # Handle categorical variables
        data_processed = data.copy()
        for col in feature_cols:
            if data_processed[col].dtype == 'object':
                le = LabelEncoder()
                data_processed[col] = le.fit_transform(data_processed[col].astype(str))
        
        # Remove rows with missing values
        data_processed = data_processed.dropna(subset=feature_cols + [target_col])
        
        X = data_processed[feature_cols].values
        y = data_processed[target_col].values
        feature_names = feature_cols
        
        return X, y, feature_names
    
    def fit(self, data: pd.DataFrame, 
            target_col: str = 'c_rice',
            use_feature_selection: bool = True,
            n_features: int = 20) -> None:
        """
        Fit Random Forest model
        
        Args:
            data: Training data
            target_col: Name of target column
            use_feature_selection: Whether to use feature selection
            n_features: Number of features to select
        """
        print(f"Fitting Random Forest model for {self.zone}...")
        
        # Prepare features
        X, y, feature_names = self.prepare_features(data, target_col)
        self.feature_names = feature_names
        
        if len(X) == 0:
            print(f"Warning: No valid data for {self.zone}, skipping model training")
            return
        
        # Feature selection
        if use_feature_selection and len(feature_names) > n_features:
            self.feature_selector = SelectKBest(f_regression, k=n_features)
            X = self.feature_selector.fit_transform(X, y)
            selected_features = np.array(feature_names)[self.feature_selector.get_support()]
            self.feature_names = selected_features.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Hyperparameter tuning (reduced for efficiency)
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }
        
        # Use time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        grid_search = GridSearchCV(
            self.model, 
            param_grid, 
            cv=tscv, 
            scoring='neg_mean_squared_error',
            n_jobs=-1
        )
        
        grid_search.fit(X_scaled, y)
        self.model = grid_search.best_estimator_
        
        self.is_fitted = True
        print(f"Random Forest model fitted successfully for {self.zone}")
        print(f"Best parameters: {grid_search.best_params_}")
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            data: Data for prediction
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X, _, _ = self.prepare_features(data, exclude_cols=['price_date', 'zone', 'c_rice', 'date'])
        
        # Apply feature selection if used
        if self.feature_selector is not None:
            X = self.feature_selector.transform(X)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return self.model.predict(X_scaled)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        return importance_df

class XGBoostModel:
    """
    XGBoost model for rice price forecasting
    """
    
    def __init__(self, zone: str, random_state: int = RANDOM_STATE):
        """
        Initialize XGBoost model
        
        Args:
            zone: Zone name
            random_state: Random state for reproducibility
        """
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not available")
        
        self.zone = zone
        self.random_state = random_state
        self.model = None
        self.scaler = StandardScaler()
        self.feature_selector = None
        self.feature_names = None
        self.is_fitted = False
        
    def prepare_features(self, data: pd.DataFrame, 
                        target_col: str = 'c_rice',
                        exclude_cols: List[str] = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Prepare features for training
        
        Args:
            data: DataFrame with features
            target_col: Name of target column
            exclude_cols: Columns to exclude from features
            
        Returns:
            Tuple of (X, y, feature_names)
        """
        if exclude_cols is None:
            exclude_cols = ['price_date', 'zone', target_col, 'date']
        
        # Select feature columns
        feature_cols = [col for col in data.columns if col not in exclude_cols]
        
        # Handle categorical variables
        data_processed = data.copy()
        for col in feature_cols:
            if data_processed[col].dtype == 'object':
                le = LabelEncoder()
                data_processed[col] = le.fit_transform(data_processed[col].astype(str))
        
        # Remove rows with missing values
        data_processed = data_processed.dropna(subset=feature_cols + [target_col])
        
        X = data_processed[feature_cols].values
        y = data_processed[target_col].values
        feature_names = feature_cols
        
        return X, y, feature_names
    
    def fit(self, data: pd.DataFrame, 
            target_col: str = 'c_rice',
            use_feature_selection: bool = True,
            n_features: int = 20) -> None:
        """
        Fit XGBoost model
        
        Args:
            data: Training data
            target_col: Name of target column
            use_feature_selection: Whether to use feature selection
            n_features: Number of features to select
        """
        print(f"Fitting XGBoost model for {self.zone}...")
        
        # Prepare features
        X, y, feature_names = self.prepare_features(data, target_col)
        self.feature_names = feature_names
        
        if len(X) == 0:
            print(f"Warning: No valid data for {self.zone}, skipping model training")
            return
        
        # Feature selection
        if use_feature_selection and len(feature_names) > n_features:
            self.feature_selector = SelectKBest(f_regression, k=n_features)
            X = self.feature_selector.fit_transform(X, y)
            selected_features = np.array(feature_names)[self.feature_selector.get_support()]
            self.feature_names = selected_features.tolist()
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Convert to DMatrix for XGBoost
        dtrain = xgb.DMatrix(X_scaled, label=y)
        
        # Hyperparameter tuning (reduced for efficiency)
        param_grid = {
            'learning_rate': [0.1, 0.2],
            'max_depth': [3, 6],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
            'n_estimators': [100, 200]
        }
        
        # Use time series cross-validation
        tscv = TimeSeriesSplit(n_splits=3)
        best_score = float('inf')
        best_params = None
        
        for params in self._param_combinations(param_grid):
            scores = []
            for train_idx, val_idx in tscv.split(X_scaled):
                X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                dtrain_fold = xgb.DMatrix(X_train, label=y_train)
                dval_fold = xgb.DMatrix(X_val, label=y_val)
                
                model = xgb.train(
                    params,
                    dtrain_fold,
                    num_boost_round=params['n_estimators'],
                    early_stopping_rounds=10,
                    evals=[(dval_fold, 'eval')],
                    verbose_eval=False
                )
                
                y_pred = model.predict(dval_fold)
                score = mean_squared_error(y_val, y_pred)
                scores.append(score)
            
            avg_score = np.mean(scores)
            if avg_score < best_score:
                best_score = avg_score
                best_params = params
        
        # Train final model with best parameters
        self.model = xgb.train(
            best_params,
            dtrain,
            num_boost_round=best_params['n_estimators']
        )
        
        self.is_fitted = True
        print(f"XGBoost model fitted successfully for {self.zone}")
        print(f"Best parameters: {best_params}")
    
    def _param_combinations(self, param_grid: Dict) -> List[Dict]:
        """
        Generate parameter combinations for grid search

        Args:
            param_grid: Parameter grid

        Returns:
            List of parameter combinations (limited to first 10 for efficiency)
        """
        from itertools import product

        keys = param_grid.keys()
        values = param_grid.values()

        combinations = []
        for combination in product(*values):
            combinations.append(dict(zip(keys, combination)))
            # Limit combinations to avoid excessive computation time
            if len(combinations) >= 10:
                break

        return combinations
    
    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            data: Data for prediction
            
        Returns:
            Array of predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X, _, _ = self.prepare_features(data, exclude_cols=['price_date', 'zone', 'c_rice', 'date'])
        
        # Apply feature selection if used
        if self.feature_selector is not None:
            X = self.feature_selector.transform(X)
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        # Convert to DMatrix
        dtest = xgb.DMatrix(X_scaled)
        
        return self.model.predict(dtest)
    
    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance
        
        Returns:
            DataFrame with feature importance
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")
        
        importance_dict = self.model.get_score(importance_type='gain')
        
        importance_df = pd.DataFrame({
            'feature': [f'f{i}' for i in range(len(self.feature_names))],
            'importance': [importance_dict.get(f'f{i}', 0) for i in range(len(self.feature_names))]
        })
        
        # Map back to actual feature names
        importance_df['feature'] = self.feature_names
        importance_df = importance_df.sort_values('importance', ascending=False)
        
        return importance_df

class MLEnsemble:
    """
    Ensemble of machine learning models
    """
    
    def __init__(self, zones: List[str], model_types: List[str] = ['random_forest', 'xgboost']):
        """
        Initialize ML ensemble
        
        Args:
            zones: List of zone names
            model_types: List of model types to include
        """
        self.zones = zones
        self.model_types = model_types
        self.models = {}
        self.is_fitted = False
        
        # Initialize models for each zone and type
        for zone in zones:
            self.models[zone] = {}
            if 'random_forest' in model_types:
                self.models[zone]['random_forest'] = RandomForestModel(zone)
            if 'xgboost' in model_types and XGBOOST_AVAILABLE:
                self.models[zone]['xgboost'] = XGBoostModel(zone)
    
    def fit_all(self, data: pd.DataFrame, 
                target_col: str = 'c_rice') -> None:
        """
        Fit all models for all zones
        
        Args:
            data: Training data
            target_col: Name of target column
        """
        print("Fitting ML models for all zones...")
        
        for zone in self.zones:
            zone_data = data[data['zone'] == zone].copy()
            
            if len(zone_data) < 24:  # Need at least 2 years of data
                print(f"Warning: Insufficient data for {zone} ({len(zone_data)} observations)")
                continue
            
            for model_type, model in self.models[zone].items():
                try:
                    model.fit(zone_data, target_col)
                except Exception as e:
                    print(f"Failed to fit {model_type} for {zone}: {e}")
                    continue
        
        self.is_fitted = True
        print("ML ensemble fitting completed")
    
    def predict_all(self, data: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Make predictions for all zones and models
        
        Args:
            data: Data for prediction
            
        Returns:
            Dictionary with predictions for each zone and model
        """
        if not self.is_fitted:
            raise ValueError("Models must be fitted before making predictions")
        
        predictions = {}
        
        for zone in self.zones:
            zone_data = data[data['zone'] == zone]
            predictions[zone] = {}
            
            for model_type, model in self.models[zone].items():
                if model.is_fitted:
                    try:
                        predictions[zone][model_type] = model.predict(zone_data)
                    except Exception as e:
                        print(f"Error predicting with {model_type} for {zone}: {e}")
                        predictions[zone][model_type] = None
        
        return predictions
    
    def get_ensemble_forecast(self, data: pd.DataFrame, 
                             method: str = 'mean') -> Dict[str, np.ndarray]:
        """
        Get ensemble forecast for all zones
        
        Args:
            data: Data for prediction
            method: Ensemble method ('mean', 'median', 'weighted')
            
        Returns:
            Dictionary with ensemble forecasts for each zone
        """
        predictions = self.predict_all(data)
        ensemble_forecasts = {}
        
        for zone in self.zones:
            zone_predictions = predictions[zone]
            valid_predictions = {k: v for k, v in zone_predictions.items() if v is not None}
            
            if not valid_predictions:
                ensemble_forecasts[zone] = None
                continue
            
            # Convert to array
            pred_array = np.array(list(valid_predictions.values()))
            
            if method == 'mean':
                ensemble_forecasts[zone] = np.mean(pred_array, axis=0)
            elif method == 'median':
                ensemble_forecasts[zone] = np.median(pred_array, axis=0)
            elif method == 'weighted':
                # Equal weights for now - can be improved with performance-based weights
                weights = np.ones(len(valid_predictions)) / len(valid_predictions)
                ensemble_forecasts[zone] = np.average(pred_array, axis=0, weights=weights)
            else:
                raise ValueError(f"Unknown ensemble method: {method}")
        
        return ensemble_forecasts
    
    def get_feature_importance(self, zone: str, model_type: str) -> pd.DataFrame:
        """
        Get feature importance for specific zone and model
        
        Args:
            zone: Zone name
            model_type: Model type
            
        Returns:
            DataFrame with feature importance
        """
        if zone not in self.models or model_type not in self.models[zone]:
            raise ValueError(f"Model {model_type} not found for zone {zone}")
        
        model = self.models[zone][model_type]
        return model.get_feature_importance()
    
    def save_models(self, output_dir: str) -> None:
        """
        Save fitted models
        
        Args:
            output_dir: Output directory path
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for zone in self.zones:
            for model_type, model in self.models[zone].items():
                if model.is_fitted:
                    model_path = output_path / f'{model_type}_model_{zone}.pkl'
                    with open(model_path, 'wb') as f:
                        pickle.dump(model, f)
        
        print(f"ML models saved to {output_path}")
    
    def load_models(self, model_dir: str) -> None:
        """
        Load fitted models
        
        Args:
            model_dir: Directory containing saved models
        """
        model_path = Path(model_dir)
        
        for zone in self.zones:
            for model_type in self.model_types:
                model_file = model_path / f'{model_type}_model_{zone}.pkl'
                if model_file.exists():
                    with open(model_file, 'rb') as f:
                        self.models[zone][model_type] = pickle.load(f)
        
        self.is_fitted = True
        print(f"ML models loaded from {model_path}")

def main():
    """
    Main function to demonstrate ML model usage
    """
    # This would be called from the main analysis pipeline
    pass

if __name__ == "__main__":
    main()

