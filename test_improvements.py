#!/usr/bin/env python3
"""
Test script to verify the improvements made to the Nigerian Rice Price Forecasting project.
"""

import sys
import unittest
from pathlib import Path
import warnings
import numpy as np
import pandas as pd

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

warnings.filterwarnings('ignore')

class TestImprovements(unittest.TestCase):
    """Test cases for the improved functionality."""

    def setUp(self):
        """Set up test data."""
        # Create sample data for testing
        dates = pd.date_range('2020-01-01', periods=100, freq='M')
        self.test_data = pd.DataFrame({
            'price_date': dates,
            'zone': ['North Central'] * 50 + ['South West'] * 50,
            'c_rice': np.random.normal(1000, 100, 100),
            'trust_rice': np.random.uniform(0.5, 1.0, 100),
            'data_coverage': np.random.uniform(0.6, 1.0, 100)
        })

    def test_data_utils_improvements(self):
        """Test improved data utilities."""
        try:
            from src.utils.data_utils import validate_data_quality, handle_missing_values

            # Test validation with valid data
            result = validate_data_quality(
                self.test_data,
                required_cols=['price_date', 'zone', 'c_rice']
            )
            self.assertIsInstance(result, dict)
            self.assertEqual(result['missing_columns'], [])

            # Test validation with empty data
            empty_df = pd.DataFrame()
            result = validate_data_quality(empty_df, required_cols=['test'])
            self.assertIn('error', result)

            # Test missing value handling with new pandas syntax
            data_with_missing = self.test_data.copy()
            data_with_missing.loc[0:5, 'c_rice'] = np.nan

            filled_data = handle_missing_values(data_with_missing, method='forward_fill')
            self.assertFalse(filled_data['c_rice'].isna().any())

            print("✓ Data utilities improvements working correctly")

        except Exception as e:
            self.fail(f"Data utilities test failed: {e}")

    def test_evaluation_improvements(self):
        """Test improved evaluation metrics."""
        try:
            from src.utils.evaluation import calculate_metrics

            # Test with valid data
            y_true = np.array([100, 110, 105, 120, 115])
            y_pred = np.array([98, 112, 107, 118, 117])

            metrics = calculate_metrics(y_true, y_pred)
            self.assertIsInstance(metrics, dict)
            self.assertIn('rmse', metrics)
            self.assertIn('mae', metrics)
            self.assertIn('mape', metrics)

            # Test with edge cases
            empty_true = np.array([])
            empty_pred = np.array([])

            metrics = calculate_metrics(empty_true, empty_pred)
            self.assertEqual(metrics, {})

            # Test with division by zero handling
            y_true_zero = np.array([0, 1, 2])
            y_pred_zero = np.array([1, 2, 3])

            metrics = calculate_metrics(y_true_zero, y_pred_zero)
            self.assertIsInstance(metrics['mape'], float)

            print("✓ Evaluation improvements working correctly")

        except Exception as e:
            self.fail(f"Evaluation test failed: {e}")

    def test_config_improvements(self):
        """Test configuration improvements."""
        try:
            from config.config import (
                LAG_PERIODS, ROLLING_WINDOWS, MAX_FEATURES,
                CV_FOLDS, MAX_ITER, N_JOBS
            )

            # Check new configuration parameters
            self.assertIsInstance(LAG_PERIODS, list)
            self.assertIsInstance(ROLLING_WINDOWS, list)
            self.assertIsInstance(MAX_FEATURES, int)
            self.assertIsInstance(CV_FOLDS, int)
            self.assertIsInstance(MAX_ITER, int)
            self.assertIsInstance(N_JOBS, int)

            print("✓ Configuration improvements working correctly")

        except Exception as e:
            self.fail(f"Configuration test failed: {e}")

    def test_enhanced_main_script(self):
        """Test enhanced main script functionality."""
        try:
            import importlib.util

            # Check if enhanced script exists and is importable
            script_path = project_root / 'run_analysis.py'
            self.assertTrue(script_path.exists())

            # Try to load the module
            spec = importlib.util.spec_from_file_location("run_analysis", script_path)
            module = importlib.util.module_from_spec(spec)

            # Check for key functions
            self.assertTrue(hasattr(module, 'check_dependencies'))
            self.assertTrue(hasattr(module, 'check_data_files'))
            self.assertTrue(hasattr(module, 'main'))

            print("✓ Enhanced main script structure correct")

        except Exception as e:
            self.fail(f"Enhanced script test failed: {e}")

    def test_requirements_update(self):
        """Test requirements.txt updates."""
        try:
            req_path = project_root / 'requirements.txt'
            self.assertTrue(req_path.exists())

            with open(req_path, 'r') as f:
                content = f.read()

            # Check for key improvements
            self.assertIn('pmdarima', content)
            self.assertIn('joblib', content)
            self.assertIn('>=', content)  # Version flexibility

            print("✓ Requirements file updated correctly")

        except Exception as e:
            self.fail(f"Requirements test failed: {e}")

def run_tests():
    """Run all improvement tests."""
    print("Testing Nigerian Rice Price Forecasting Improvements")
    print("=" * 60)

    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestImprovements)

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("\n" + "=" * 60)
    if result.wasSuccessful():
        print("✓ All improvement tests passed!")
        print("The code improvements are working correctly.")
    else:
        print("✗ Some tests failed.")
        print("Check the output above for details.")

    return result.wasSuccessful()

if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)