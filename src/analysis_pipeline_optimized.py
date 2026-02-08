"""
Optimized analysis pipeline for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings
from typing import Dict, List, Tuple, Optional
import json
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.config import *
from src.models.arima_models import ARIMAEnsemble
from src.models.ml_models import MLEnsemble
from src.utils.evaluation import *

warnings.filterwarnings('ignore')

class OptimizedAnalysisPipeline:
    """
    Optimized analysis pipeline for rice price forecasting
    """
    
    def __init__(self):
        """
        Initialize analysis pipeline
        """
        self.arima_ensemble = None
        self.ml_ensemble = None
        self.results = {}
        
    def load_processed_data(self) -> Dict[str, pd.DataFrame]:
        """
        Load preprocessed data
        
        Returns:
            Dictionary with processed datasets
        """
        print("Loading processed data...")
        print("  - Loading zone rice prices...")
        processed_data = {}
        
        # Load main datasets
        processed_data['zone_prices'] = pd.read_csv(PROCESSED_DATA_DIR / 'zone_rice_prices.csv')
        print(f"    ✓ Loaded zone prices: {processed_data['zone_prices'].shape}")
        
        print("  - Loading macro data...")
        processed_data['macro_data'] = pd.read_csv(PROCESSED_DATA_DIR / 'macro_data.csv')
        print(f"    ✓ Loaded macro data: {processed_data['macro_data'].shape}")
        
        print("  - Loading features dataset...")
        processed_data['features'] = pd.read_csv(PROCESSED_DATA_DIR / 'features_dataset.csv')
        print(f"    ✓ Loaded features: {processed_data['features'].shape}")
        
        print("  - Converting date columns...")
        # Convert date columns
        processed_data['zone_prices']['price_date'] = pd.to_datetime(processed_data['zone_prices']['price_date'])
        processed_data['macro_data']['date'] = pd.to_datetime(processed_data['macro_data']['date'])
        processed_data['features']['price_date'] = pd.to_datetime(processed_data['features']['price_date'])
        print("    ✓ Date columns converted")
        
        # Load train/test splits
        print("  - Checking for train/test splits...")
        try:
            processed_data['train'] = pd.read_csv(PROCESSED_DATA_DIR / 'train_data.csv')
            processed_data['validation'] = pd.read_csv(PROCESSED_DATA_DIR / 'validation_data.csv')
            processed_data['test'] = pd.read_csv(PROCESSED_DATA_DIR / 'test_data.csv')
            
            # Convert date columns for splits
            for split in ['train', 'validation', 'test']:
                processed_data[split]['price_date'] = pd.to_datetime(processed_data[split]['price_date'])
            print("    ✓ Train/test splits loaded from files")
        except FileNotFoundError:
            print("    - Train/test splits not found. Creating them...")
            processed_data.update(self._create_train_test_splits(processed_data['features']))
            print("    ✓ Train/test splits created")
        
        print(f"\nFinal loaded data shapes:")
        for key, df in processed_data.items():
            print(f"  {key}: {df.shape}")
        
        return processed_data
    
    def _create_train_test_splits(self, features_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Create train/validation/test splits
        
        Args:
            features_df: Features DataFrame
            
        Returns:
            Dictionary with train, validation, and test sets
        """
        print("    - Creating train/validation/test splits...")
        
        # Convert date strings to datetime
        train_start = pd.to_datetime(TRAIN_START)
        train_end = pd.to_datetime(TRAIN_END)
        val_start = pd.to_datetime(VAL_START)
        val_end = pd.to_datetime(VAL_END)
        test_start = pd.to_datetime(TEST_START)
        test_end = pd.to_datetime(TEST_END)
        
        print(f"    - Date ranges: Train({train_start} to {train_end}), Val({val_start} to {val_end}), Test({test_start} to {test_end})")
        
        # Create splits
        print("    - Filtering training data...")
        train_data = features_df[(features_df['price_date'] >= train_start) & (features_df['price_date'] <= train_end)]
        print(f"      ✓ Training data: {len(train_data)} records")
        
        print("    - Filtering validation data...")
        val_data = features_df[(features_df['price_date'] >= val_start) & (features_df['price_date'] <= val_end)]
        print(f"      ✓ Validation data: {len(val_data)} records")
        
        print("    - Filtering test data...")
        test_data = features_df[(features_df['price_date'] >= test_start) & (features_df['price_date'] <= test_end)]
        print(f"      ✓ Test data: {len(test_data)} records")
        
        return {
            'train': train_data,
            'validation': val_data,
            'test': test_data
        }
    
    def run_arima_analysis(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """
        Run ARIMA analysis
        
        Args:
            processed_data: Dictionary with processed datasets
            
        Returns:
            Dictionary with ARIMA results
        """
        print("=" * 60)
        print("STEP 2: ARIMA MODEL ANALYSIS")
        print("=" * 60)
        
        # Get zone-level data
        zone_data = processed_data['zone_prices']
        zones = zone_data['zone'].unique().tolist()
        
        print(f"Zones available: {zones}")
        print(f"Zone data shape: {zone_data.shape}")
        
        # Initialize ARIMA ensemble
        print("  - Initializing ARIMA ensemble...")
        self.arima_ensemble = ARIMAEnsemble(zones)
        print("    ✓ ARIMA ensemble initialized")
        
        # Prepare data for ARIMA
        print("  - Preparing ARIMA data...")
        arima_data = zone_data.copy()
        arima_data = arima_data.sort_values(['zone', 'price_date'])
        print(f"    ✓ Sorted data by zone and date")
        
        # Add macro variables as exogenous variables
        print("  - Merging with macro data...")
        macro_data = processed_data['macro_data']
        arima_data = pd.merge(
            arima_data, 
            macro_data[['date', 'c_exchange_rate_unofficial', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']], 
            left_on='price_date', 
            right_on='date', 
            how='left'
        )
        print(f"    ✓ Merged with macro data: {arima_data.shape}")

        exog_cols = [col for col in ['c_exchange_rate_unofficial', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']
                     if col in arima_data.columns]
        print(f"    ✓ Available exogenous variables: {exog_cols}")
        
        # Fit ARIMA models
        print("  - Fitting ARIMA models for each zone...")
        self.arima_ensemble.fit_all(arima_data, exog_cols=exog_cols)
        print("    ✓ ARIMA models fitted")
        
        # Make predictions on test set
        print("  - Preparing test data for predictions...")
        test_data = processed_data['test']
        test_data = test_data.sort_values(['zone', 'price_date'])
        print(f"    ✓ Test data prepared: {test_data.shape}")
        
        # Prepare exogenous variables for test set
        print("  - Merging test data with macro variables...")
        test_data = pd.merge(
            test_data, 
            macro_data[['date', 'c_exchange_rate_unofficial', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']], 
            left_on='price_date', 
            right_on='date', 
            how='left'
        )
        print(f"    ✓ Test data merged: {test_data.shape}")
        
        # Make predictions
        print("  - Making ARIMA predictions...")
        arima_predictions = {}
        for i, zone in enumerate(zones, 1):
            print(f"    - Predicting for {zone} ({i}/{len(zones)})...")
            zone_test = test_data[test_data['zone'] == zone]
            if len(zone_test) > 0 and self.arima_ensemble.models[zone].is_fitted:
                try:
                    exog_test = zone_test[exog_cols] if exog_cols else None
                    predictions = self.arima_ensemble.models[zone].predict(len(zone_test), exog_test)
                    arima_predictions[zone] = predictions
                    print(f"      ✓ {zone}: {len(predictions)} predictions")
                except Exception as e:
                    print(f"      ✗ Error predicting for {zone}: {e}")
                    arima_predictions[zone] = None
            else:
                print(f"      ✗ No data or model not fitted for {zone}")
                arima_predictions[zone] = None
        
        # Evaluate ARIMA models
        print("  - Evaluating ARIMA models...")
        arima_results = self._evaluate_arima_models(test_data, arima_predictions)
        print("    ✓ ARIMA models evaluated")
        
        # Save ARIMA models
        print("  - Saving ARIMA models...")
        self.arima_ensemble.save_models(str(MODELS_DIR / 'arima'))
        print("    ✓ ARIMA models saved")
        
        self.results['arima'] = arima_results
        print("ARIMA analysis completed successfully!")
        
        return arima_results
    
    def run_ml_analysis(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """
        Run machine learning analysis
        
        Args:
            processed_data: Dictionary with processed datasets
            
        Returns:
            Dictionary with ML results
        """
        print("=" * 60)
        print("STEP 3: MACHINE LEARNING ANALYSIS")
        print("=" * 60)
        
        # Get feature data
        features_data = processed_data['features']
        zones = features_data['zone'].unique().tolist()
        
        print(f"Zones available: {zones}")
        print(f"Features data shape: {features_data.shape}")
        
        # Initialize ML ensemble
        print("  - Initializing ML ensemble...")
        self.ml_ensemble = MLEnsemble(zones)
        print("    ✓ ML ensemble initialized")
        
        # Fit ML models
        print("  - Fitting ML models for each zone...")
        print("    - This may take several minutes...")
        self.ml_ensemble.fit_all(features_data)
        print("    ✓ ML models fitted")
        
        # Make predictions on test set
        print("  - Making ML predictions...")
        test_data = processed_data['test']
        ml_predictions = self.ml_ensemble.predict_all(test_data)
        print("    ✓ ML predictions completed")
        
        # Evaluate ML models
        print("  - Evaluating ML models...")
        ml_results = self._evaluate_ml_models(test_data, ml_predictions)
        print("    ✓ ML models evaluated")
        
        # Save ML models
        print("  - Saving ML models...")
        self.ml_ensemble.save_models(str(MODELS_DIR / 'ml'))
        print("    ✓ ML models saved")
        
        self.results['ml'] = ml_results
        print("Machine learning analysis completed successfully!")
        
        return ml_results
    
    def run_ensemble_analysis(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """
        Run ensemble analysis combining ARIMA and ML models
        
        Args:
            processed_data: Dictionary with processed datasets
            
        Returns:
            Dictionary with ensemble results
        """
        print("=" * 60)
        print("STEP 4: ENSEMBLE ANALYSIS")
        print("=" * 60)
        
        test_data = processed_data['test']
        zones = test_data['zone'].unique().tolist()
        
        # Get predictions from both model types
        arima_predictions = {}
        ml_predictions = {}
        
        for zone in zones:
            zone_test = test_data[test_data['zone'] == zone]
            
            # ARIMA predictions
            if self.arima_ensemble and self.arima_ensemble.models[zone].is_fitted:
                try:
                    exog_cols = ['c_exchange_rate_unofficial', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']
                    available_exog = [col for col in exog_cols if col in zone_test.columns]
                    exog_test = zone_test[available_exog] if available_exog else None
                    arima_pred = self.arima_ensemble.models[zone].predict(len(zone_test), exog_test)
                    arima_predictions[zone] = arima_pred
                except Exception as e:
                    print(f"Error getting ARIMA prediction for {zone}: {e}")
                    # Try without exogenous variables
                    try:
                        arima_pred = self.arima_ensemble.models[zone].predict(len(zone_test), None)
                        arima_predictions[zone] = arima_pred
                        print(f"  Fallback prediction successful for {zone}")
                    except Exception as e2:
                        print(f"  Complete prediction failure for {zone}: {e2}")
                        arima_predictions[zone] = None
            
            # ML predictions
            if self.ml_ensemble:
                ml_pred = self.ml_ensemble.predict_all(zone_test)
                if zone in ml_pred and ml_pred[zone]:
                    # Use ensemble of ML models
                    valid_preds = [pred for pred in ml_pred[zone].values() if pred is not None]
                    if valid_preds:
                        ml_predictions[zone] = np.mean(valid_preds, axis=0)
                    else:
                        ml_predictions[zone] = None
                else:
                    ml_predictions[zone] = None
        
        # Create ensemble predictions
        ensemble_predictions = {}
        for zone in zones:
            arima_pred = arima_predictions.get(zone)
            ml_pred = ml_predictions.get(zone)
            
            if arima_pred is not None and ml_pred is not None:
                # Weighted average (can be optimized based on performance)
                ensemble_predictions[zone] = 0.5 * arima_pred + 0.5 * ml_pred
            elif arima_pred is not None:
                ensemble_predictions[zone] = arima_pred
            elif ml_pred is not None:
                ensemble_predictions[zone] = ml_pred
            else:
                ensemble_predictions[zone] = None
        
        # Evaluate ensemble
        ensemble_results = self._evaluate_ensemble_models(test_data, ensemble_predictions)
        
        self.results['ensemble'] = ensemble_results
        print("Ensemble analysis completed successfully!")
        
        return ensemble_results
    
    def _evaluate_arima_models(self, test_data: pd.DataFrame, 
                              predictions: Dict[str, np.ndarray]) -> Dict[str, any]:
        """
        Evaluate ARIMA models
        
        Args:
            test_data: Test dataset
            predictions: ARIMA predictions
            
        Returns:
            Dictionary with evaluation results
        """
        results = {}
        
        # Overall evaluation
        all_true = []
        all_pred = []
        all_zones = []
        
        for zone in test_data['zone'].unique():
            zone_data = test_data[test_data['zone'] == zone]
            zone_pred = predictions.get(zone)
            
            if zone_pred is not None and len(zone_pred) == len(zone_data):
                all_true.extend(zone_data['c_rice'].values)
                all_pred.extend(zone_pred)
                all_zones.extend([zone] * len(zone_data))
        
        if all_true and all_pred:
            results['overall_metrics'] = calculate_metrics(np.array(all_true), np.array(all_pred))
            results['zone_metrics'] = evaluate_by_zone(
                pd.Series(all_true), 
                pd.Series(all_pred), 
                pd.Series(all_zones)
            )
        
        return results
    
    def _evaluate_ml_models(self, test_data: pd.DataFrame, 
                           predictions: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, any]:
        """
        Evaluate ML models
        
        Args:
            test_data: Test dataset
            predictions: ML predictions
            
        Returns:
            Dictionary with evaluation results
        """
        results = {}
        
        # Evaluate each model type
        for model_type in ['random_forest', 'xgboost']:
            model_true = []
            model_pred = []
            model_zones = []
            
            for zone in test_data['zone'].unique():
                zone_data = test_data[test_data['zone'] == zone]
                zone_pred = predictions.get(zone, {}).get(model_type)
                
                if zone_pred is not None and len(zone_pred) == len(zone_data):
                    model_true.extend(zone_data['c_rice'].values)
                    model_pred.extend(zone_pred)
                    model_zones.extend([zone] * len(zone_data))
            
            if model_true and model_pred:
                results[f'{model_type}_metrics'] = calculate_metrics(
                    np.array(model_true), 
                    np.array(model_pred)
                )
                results[f'{model_type}_zone_metrics'] = evaluate_by_zone(
                    pd.Series(model_true), 
                    pd.Series(model_pred), 
                    pd.Series(model_zones)
                )
        
        return results
    
    def _evaluate_ensemble_models(self, test_data: pd.DataFrame, 
                                 predictions: Dict[str, np.ndarray]) -> Dict[str, any]:
        """
        Evaluate ensemble models
        
        Args:
            test_data: Test dataset
            predictions: Ensemble predictions
            
        Returns:
            Dictionary with evaluation results
        """
        results = {}
        
        # Overall evaluation
        all_true = []
        all_pred = []
        all_zones = []
        
        for zone in test_data['zone'].unique():
            zone_data = test_data[test_data['zone'] == zone]
            zone_pred = predictions.get(zone)
            
            if zone_pred is not None and len(zone_pred) == len(zone_data):
                all_true.extend(zone_data['c_rice'].values)
                all_pred.extend(zone_pred)
                all_zones.extend([zone] * len(zone_data))
        
        if all_true and all_pred:
            results['overall_metrics'] = calculate_metrics(np.array(all_true), np.array(all_pred))
            results['zone_metrics'] = evaluate_by_zone(
                pd.Series(all_true), 
                pd.Series(all_pred), 
                pd.Series(all_zones)
            )
        
        return results
    
    def generate_visualizations(self, processed_data: Dict[str, pd.DataFrame]) -> None:
        """
        Generate comprehensive visualizations
        
        Args:
            processed_data: Dictionary with processed datasets
        """
        print("=" * 60)
        print("STEP 5: GENERATING VISUALIZATIONS")
        print("=" * 60)
        
        # Create visualization directory
        viz_dir = RESULTS_DIR / 'visualizations'
        viz_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Time series of rice prices by zone
        self._plot_zone_time_series(processed_data['zone_prices'], viz_dir)
        
        # Plot 2: Model performance comparison
        self._plot_model_comparison(viz_dir)
        
        # Plot 3: Feature importance
        self._plot_feature_importance(viz_dir)
        
        print(f"Visualizations saved to {viz_dir}")
    
    def _plot_zone_time_series(self, zone_data: pd.DataFrame, output_dir: Path) -> None:
        """
        Plot time series of rice prices by zone
        """
        plt.figure(figsize=(15, 10))
        
        zones = zone_data['zone'].unique()
        for i, zone in enumerate(zones, 1):
            plt.subplot(2, 2, i)
            zone_series = zone_data[zone_data['zone'] == zone]
            plt.plot(zone_series['price_date'], zone_series['c_rice'], linewidth=2)
            plt.title(f'{zone} - Rice Prices Over Time')
            plt.xlabel('Date')
            plt.ylabel('Rice Price (NGN)')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'zone_time_series.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_model_comparison(self, output_dir: Path) -> None:
        """
        Plot model performance comparison
        """
        if not self.results:
            return
        
        # Extract metrics for comparison
        models = []
        rmse_scores = []
        
        if 'arima' in self.results and 'overall_metrics' in self.results['arima']:
            models.append('ARIMA')
            rmse_scores.append(self.results['arima']['overall_metrics']['rmse'])
        
        if 'ml' in self.results:
            if 'random_forest_metrics' in self.results['ml']:
                models.append('Random Forest')
                rmse_scores.append(self.results['ml']['random_forest_metrics']['rmse'])
            
            if 'xgboost_metrics' in self.results['ml']:
                models.append('XGBoost')
                rmse_scores.append(self.results['ml']['xgboost_metrics']['rmse'])
        
        if 'ensemble' in self.results and 'overall_metrics' in self.results['ensemble']:
            models.append('Ensemble')
            rmse_scores.append(self.results['ensemble']['overall_metrics']['rmse'])
        
        if models:
            plt.figure(figsize=(10, 6))
            bars = plt.bar(models, rmse_scores)
            plt.title('Model Performance Comparison (RMSE)')
            plt.xlabel('Model')
            plt.ylabel('RMSE')
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar, score in zip(bars, rmse_scores):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{score:.2f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_feature_importance(self, output_dir: Path) -> None:
        """
        Plot feature importance for ML models
        """
        if not self.ml_ensemble:
            return
        
        # Get feature importance for each model type
        for model_type in ['random_forest', 'xgboost']:
            all_importance = []
            
            for zone in self.ml_ensemble.zones:
                if zone in self.ml_ensemble.models and model_type in self.ml_ensemble.models[zone]:
                    model = self.ml_ensemble.models[zone][model_type]
                    if model.is_fitted:
                        try:
                            importance_df = model.get_feature_importance()
                            importance_df['zone'] = zone
                            all_importance.append(importance_df)
                        except:
                            continue
            
            if all_importance:
                combined_importance = pd.concat(all_importance, ignore_index=True)
                
                # Average importance across zones
                avg_importance = combined_importance.groupby('feature')['importance'].mean().sort_values(ascending=False)
                
                # Plot top 20 features
                top_features = avg_importance.head(20)
                
                plt.figure(figsize=(12, 8))
                top_features.plot(kind='barh')
                plt.title(f'Feature Importance - {model_type.title()}')
                plt.xlabel('Importance')
                plt.tight_layout()
                plt.savefig(output_dir / f'feature_importance_{model_type}.png', dpi=300, bbox_inches='tight')
                plt.close()
    
    def save_results(self) -> None:
        """
        Save all results to files
        """
        print("=" * 60)
        print("STEP 6: SAVING RESULTS")
        print("=" * 60)
        
        # Save results to JSON
        results_file = RESULTS_DIR / 'analysis_results.json'
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = self._prepare_json_results(self.results)
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"Results saved to {results_file}")
    
    def _prepare_json_results(self, results: Dict) -> Dict:
        """
        Prepare results for JSON serialization
        
        Args:
            results: Results dictionary
            
        Returns:
            JSON-serializable results dictionary
        """
        json_results = {}
        
        for key, value in results.items():
            if isinstance(value, dict):
                json_results[key] = self._prepare_json_results(value)
            elif isinstance(value, pd.DataFrame):
                json_results[key] = value.to_dict('records')
            elif isinstance(value, np.ndarray):
                json_results[key] = value.tolist()
            elif isinstance(value, (np.integer, np.floating)):
                json_results[key] = float(value)
            else:
                json_results[key] = value
        
        return json_results
    
    def run_full_analysis(self) -> Dict[str, any]:
        """
        Run the complete analysis pipeline
        
        Returns:
            Dictionary with all results
        """
        print("Starting Nigerian Rice Price Forecasting Analysis")
        print("=" * 60)
        
        try:
            # Step 1: Load processed data
            processed_data = self.load_processed_data()
            
            # Step 2: ARIMA analysis
            arima_results = self.run_arima_analysis(processed_data)
            
            # Step 3: ML analysis
            ml_results = self.run_ml_analysis(processed_data)
            
            # Step 4: Ensemble analysis
            ensemble_results = self.run_ensemble_analysis(processed_data)
            
            # Step 5: Generate visualizations
            self.generate_visualizations(processed_data)
            
            # Step 6: Save results
            self.save_results()
            
            print("=" * 60)
            print("ANALYSIS COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            
            return self.results
            
        except Exception as e:
            print(f"Error in analysis pipeline: {e}")
            raise

def main():
    """
    Main function to run the optimized analysis pipeline
    """
    pipeline = OptimizedAnalysisPipeline()
    results = pipeline.run_full_analysis()
    return results

if __name__ == "__main__":
    main()
