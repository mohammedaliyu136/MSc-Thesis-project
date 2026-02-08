"""
Memory-optimized analysis pipeline for Nigerian Rice Price Forecasting project
Handles large datasets efficiently with chunked processing and memory management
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
import gc
import logging

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from config.config import *
from src.utils.memory_optimized_loader import (
    ChunkedDataLoader, MemoryMonitor,
    optimize_features_loading, create_memory_efficient_splits
)
from src.models.arima_models import ARIMAEnsemble
from src.models.ml_models import MLEnsemble
from src.utils.evaluation import *

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MemoryOptimizedAnalysisPipeline:
    """
    Memory-optimized analysis pipeline for rice price forecasting
    """

    def __init__(self, max_features: int = 50, chunk_size: int = 5000):
        """
        Initialize memory-optimized pipeline

        Args:
            max_features: Maximum number of features to use (memory limit)
            chunk_size: Chunk size for data loading
        """
        self.max_features = max_features
        self.chunk_size = chunk_size
        self.arima_ensemble = None
        self.ml_ensemble = None
        self.results = {}
        self.memory_monitor = MemoryMonitor()

        logger.info(f"Initialized memory-optimized pipeline:")
        logger.info(f"  Max features: {max_features}")
        logger.info(f"  Chunk size: {chunk_size:,}")

    def load_processed_data_optimized(self) -> Dict[str, pd.DataFrame]:
        """
        Load processed data with memory optimization

        Returns:
            Dictionary with optimized datasets
        """
        logger.info("=" * 50)
        logger.info("LOADING DATA WITH MEMORY OPTIMIZATION")
        logger.info("=" * 50)

        self.memory_monitor.log_memory_usage("before data loading")

        processed_data = {}

        # 1. Load zone prices (small dataset)
        logger.info("Loading zone prices...")
        zone_prices = pd.read_csv(PROCESSED_DATA_DIR / 'zone_rice_prices.csv')
        zone_prices['price_date'] = pd.to_datetime(zone_prices['price_date'])

        processed_data['zone_prices'] = zone_prices
        logger.info(f"  ✓ Zone prices: {zone_prices.shape}")

        # 2. Load macro data (medium dataset)
        logger.info("Loading macro data...")
        macro_data = pd.read_csv(PROCESSED_DATA_DIR / 'macro_data.csv')
        macro_data['date'] = pd.to_datetime(macro_data['date'])

        processed_data['macro_data'] = macro_data
        logger.info(f"  ✓ Macro data: {macro_data.shape}")

        self.memory_monitor.log_memory_usage("after basic data loading")

        # 3. Load features with optimization (large dataset)
        logger.info("Loading features dataset with optimization...")
        zones = zone_prices['zone'].unique().tolist()

        features_data = optimize_features_loading(
            str(PROCESSED_DATA_DIR / 'features_dataset.csv'),
            target_zones=zones,
            max_features=self.max_features
        )

        processed_data['features'] = features_data
        logger.info(f"  ✓ Features: {features_data.shape}")

        self.memory_monitor.log_memory_usage("after features loading")

        # 4. Create memory-efficient splits
        logger.info("Creating data splits...")
        splits = create_memory_efficient_splits(
            features_data,
            train_end=TRAIN_END,
            val_end=VAL_END
        )

        processed_data.update(splits)

        # 5. Data validation
        self._validate_loaded_data(processed_data)

        self.memory_monitor.log_memory_usage("after data processing")

        return processed_data

    def _validate_loaded_data(self, data: Dict[str, pd.DataFrame]):
        """Validate loaded data integrity"""
        logger.info("Validating loaded data...")

        required_keys = ['zone_prices', 'macro_data', 'features', 'train', 'validation', 'test']
        for key in required_keys:
            if key not in data:
                raise ValueError(f"Missing required dataset: {key}")

        # Check zones consistency
        zones_zone_data = set(data['zone_prices']['zone'].unique())
        zones_features = set(data['features']['zone'].unique())

        if zones_zone_data != zones_features:
            logger.warning(f"Zone mismatch: {zones_zone_data} vs {zones_features}")

        logger.info(f"  ✓ Data validation passed")
        logger.info(f"  ✓ Zones: {sorted(zones_zone_data)}")

    def run_memory_efficient_arima_analysis(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """
        Run ARIMA analysis with memory optimization

        Args:
            processed_data: Dictionary with processed datasets

        Returns:
            Dictionary with ARIMA results
        """
        logger.info("=" * 50)
        logger.info("MEMORY-EFFICIENT ARIMA ANALYSIS")
        logger.info("=" * 50)

        self.memory_monitor.log_memory_usage("before ARIMA")

        # Get zone-level data
        zone_data = processed_data['zone_prices']
        zones = zone_data['zone'].unique().tolist()

        # Initialize ARIMA ensemble
        self.arima_ensemble = ARIMAEnsemble(zones)

        # Prepare data for ARIMA with memory efficiency
        arima_data = zone_data.copy()
        arima_data = arima_data.sort_values(['zone', 'price_date'])

        # Add macro variables (only essential ones to save memory)
        macro_data = processed_data['macro_data']
        essential_macro_cols = ['date', 'c_exchange_rate_unofficial', 'c_fuel_diesel']
        available_macro_cols = [col for col in essential_macro_cols if col in macro_data.columns]

        if available_macro_cols:
            arima_data = pd.merge(
                arima_data,
                macro_data[available_macro_cols],
                left_on='price_date',
                right_on='date',
                how='left'
            )

        exog_cols = [col for col in essential_macro_cols[1:] if col in arima_data.columns]
        logger.info(f"  Using exogenous variables: {exog_cols}")

        # Fit ARIMA models
        try:
            self.arima_ensemble.fit_all(arima_data, exog_cols=exog_cols)
        except Exception as e:
            logger.warning(f"ARIMA fitting issue: {e}, continuing with available models")

        # Make predictions on test set with memory efficiency
        test_data = processed_data['test'].copy()
        arima_predictions = self._make_arima_predictions(test_data, exog_cols)

        # Evaluate ARIMA models
        arima_results = self._evaluate_arima_models(test_data, arima_predictions)

        # Save ARIMA models
        self.arima_ensemble.save_models(str(MODELS_DIR / 'arima'))

        self.results['arima'] = arima_results
        self.memory_monitor.log_memory_usage("after ARIMA")

        # Clean up memory
        del arima_data
        gc.collect()

        logger.info("ARIMA analysis completed!")
        return arima_results

    def _make_arima_predictions(self, test_data: pd.DataFrame, exog_cols: List[str]) -> Dict[str, np.ndarray]:
        """Make ARIMA predictions with error handling"""
        arima_predictions = {}

        for zone in test_data['zone'].unique():
            zone_test = test_data[test_data['zone'] == zone]

            if len(zone_test) > 0 and zone in self.arima_ensemble.models:
                if self.arima_ensemble.models[zone].is_fitted:
                    try:
                        available_exog = [col for col in exog_cols if col in zone_test.columns]
                        exog_test = zone_test[available_exog] if available_exog else None

                        predictions = self.arima_ensemble.models[zone].predict(len(zone_test), exog_test)
                        arima_predictions[zone] = predictions
                        logger.info(f"    ✓ {zone}: {len(predictions)} predictions")

                    except Exception as e:
                        logger.warning(f"    ✗ ARIMA prediction failed for {zone}: {e}")
                        arima_predictions[zone] = None
                else:
                    logger.warning(f"    ✗ ARIMA model not fitted for {zone}")
                    arima_predictions[zone] = None

        return arima_predictions

    def run_memory_efficient_ml_analysis(self, processed_data: Dict[str, pd.DataFrame]) -> Dict[str, any]:
        """
        Run ML analysis with memory optimization

        Args:
            processed_data: Dictionary with processed datasets

        Returns:
            Dictionary with ML results
        """
        logger.info("=" * 50)
        logger.info("MEMORY-EFFICIENT ML ANALYSIS")
        logger.info("=" * 50)

        self.memory_monitor.log_memory_usage("before ML")

        # Get optimized feature data
        features_data = processed_data['train'].copy()
        zones = features_data['zone'].unique().tolist()

        # Initialize ML ensemble with memory considerations
        available_models = ['random_forest']  # Start with one model to save memory
        if len(features_data) < 50000:  # Only use XGBoost for smaller datasets
            available_models.append('xgboost')

        self.ml_ensemble = MLEnsemble(zones, model_types=available_models)

        # Fit ML models with reduced feature set
        logger.info(f"Training ML models: {available_models}")
        logger.info(f"Feature set size: {features_data.shape[1]} columns")

        try:
            self.ml_ensemble.fit_all(features_data)
        except Exception as e:
            logger.warning(f"ML fitting issue: {e}, continuing with available models")

        # Make predictions on test set
        test_data = processed_data['test']
        ml_predictions = self.ml_ensemble.predict_all(test_data)

        # Evaluate ML models
        ml_results = self._evaluate_ml_models(test_data, ml_predictions)

        # Save ML models
        self.ml_ensemble.save_models(str(MODELS_DIR / 'ml'))

        self.results['ml'] = ml_results
        self.memory_monitor.log_memory_usage("after ML")

        # Clean up memory
        del features_data
        gc.collect()

        logger.info("ML analysis completed!")
        return ml_results

    def _evaluate_arima_models(self, test_data: pd.DataFrame, predictions: Dict[str, np.ndarray]) -> Dict[str, any]:
        """Evaluate ARIMA models with memory efficiency"""
        results = {}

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

    def _evaluate_ml_models(self, test_data: pd.DataFrame, predictions: Dict[str, Dict[str, np.ndarray]]) -> Dict[str, any]:
        """Evaluate ML models with memory efficiency"""
        results = {}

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

        return results

    def run_full_memory_optimized_analysis(self) -> Dict[str, any]:
        """
        Run the complete memory-optimized analysis pipeline

        Returns:
            Dictionary with all results
        """
        logger.info("Starting Memory-Optimized Nigerian Rice Price Forecasting Analysis")
        logger.info("=" * 70)

        start_time = datetime.now()
        self.memory_monitor.log_memory_usage("pipeline start")

        try:
            # Step 1: Load data with optimization
            processed_data = self.load_processed_data_optimized()

            # Step 2: ARIMA analysis
            arima_results = self.run_memory_efficient_arima_analysis(processed_data)

            # Step 3: ML analysis
            ml_results = self.run_memory_efficient_ml_analysis(processed_data)

            # Step 4: Save results
            self.save_results()

            end_time = datetime.now()
            duration = end_time - start_time

            self.memory_monitor.log_memory_usage("pipeline end")

            logger.info("=" * 70)
            logger.info("MEMORY-OPTIMIZED ANALYSIS COMPLETED SUCCESSFULLY!")
            logger.info(f"Total execution time: {duration}")
            logger.info("=" * 70)

            return self.results

        except Exception as e:
            logger.error(f"Error in memory-optimized analysis pipeline: {e}")
            self.memory_monitor.log_memory_usage("error state")
            raise

    def save_results(self) -> None:
        """Save all results to files"""
        logger.info("Saving results...")

        # Save results to JSON
        results_file = RESULTS_DIR / 'memory_optimized_analysis_results.json'

        # Convert numpy arrays to lists for JSON serialization
        json_results = self._prepare_json_results(self.results)

        # Add metadata
        json_results['metadata'] = {
            'timestamp': datetime.now().isoformat(),
            'pipeline_type': 'memory_optimized',
            'max_features': self.max_features,
            'chunk_size': self.chunk_size,
            'final_memory_usage': self.memory_monitor.get_memory_usage()
        }

        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)

        logger.info(f"Results saved to {results_file}")

    def _prepare_json_results(self, results: Dict) -> Dict:
        """Prepare results for JSON serialization"""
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

def main():
    """Main function to run the memory-optimized analysis pipeline"""
    pipeline = MemoryOptimizedAnalysisPipeline(max_features=30, chunk_size=2000)
    results = pipeline.run_full_memory_optimized_analysis()
    return results

if __name__ == "__main__":
    main()