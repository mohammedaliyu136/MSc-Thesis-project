#!/usr/bin/env python3
"""
Enhanced main execution script for Nigerian Rice Price Forecasting project
This script provides improved error handling, logging, and progress tracking.
"""

import sys
import logging
from pathlib import Path
import warnings
import argparse
from datetime import datetime
import traceback

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('analysis.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

def check_dependencies():
    """Check if all required dependencies are available."""
    required_packages = [
        ('pandas', 'pd'),
        ('numpy', 'np'),
        ('matplotlib', None),
        ('seaborn', 'sns'),
        ('sklearn', None),
    ]

    optional_packages = [
        ('statsmodels', None),
        ('xgboost', None),
        ('pmdarima', None)
    ]

    missing_required = []
    missing_optional = []

    for package, alias in required_packages:
        try:
            if package == 'sklearn':
                import sklearn
            else:
                if alias:
                    exec(f"import {package} as {alias}")
                else:
                    exec(f"import {package}")
        except ImportError:
            missing_required.append(package)

    for package, alias in optional_packages:
        try:
            if alias:
                exec(f"import {package} as {alias}")
            else:
                exec(f"import {package}")
        except ImportError:
            missing_optional.append(package)

    if missing_required:
        logger.error(f"Missing required packages: {missing_required}")
        logger.error("Please install required packages using: pip install -r requirements.txt")
        return False

    if missing_optional:
        logger.warning(f"Missing optional packages: {missing_optional}")
        logger.warning("Some functionality may be limited")

    return True

def check_data_files():
    """Check if required data files exist."""
    from config.config import RAW_DATA_DIR

    required_files = [
        'food_price_data2.csv',
        'filtered_exchange_rate_df.csv',
        'filtered_energy.csv'
    ]

    missing_files = []
    for filename in required_files:
        filepath = RAW_DATA_DIR / filename
        if not filepath.exists():
            missing_files.append(str(filepath))

    if missing_files:
        logger.error(f"Missing required data files: {missing_files}")
        return False

    return True

def run_optimized_analysis():
    """Run the optimized analysis pipeline with memory safeguards."""
    try:
        # Check available memory before deciding on pipeline
        try:
            import psutil
            available_memory_gb = psutil.virtual_memory().available / (1024**3)
            logger.info(f"Available memory: {available_memory_gb:.1f} GB")
            use_memory_optimized = available_memory_gb < 8.0
        except ImportError:
            logger.warning("psutil not available, defaulting to memory-optimized pipeline")
            use_memory_optimized = True

        # Use memory-optimized pipeline if memory is limited or for large datasets
        if use_memory_optimized:
            logger.info("Using memory-optimized pipeline for large dataset handling")
            from src.analysis_pipeline_memory_optimized import MemoryOptimizedAnalysisPipeline

            pipeline = MemoryOptimizedAnalysisPipeline(max_features=30, chunk_size=2000)
            results = pipeline.run_full_memory_optimized_analysis()

        else:
            logger.info("Using standard optimized pipeline")
            from src.analysis_pipeline_optimized import OptimizedAnalysisPipeline

            pipeline = OptimizedAnalysisPipeline()
            results = pipeline.run_full_analysis()

        logger.info("Analysis completed successfully!")
        return results

    except ImportError as e:
        logger.error(f"Cannot import pipeline modules: {e}")
        logger.info("Falling back to memory-optimized pipeline...")
        try:
            from src.analysis_pipeline_memory_optimized import MemoryOptimizedAnalysisPipeline
            pipeline = MemoryOptimizedAnalysisPipeline(max_features=20, chunk_size=1000)
            results = pipeline.run_full_memory_optimized_analysis()
            return results
        except Exception as fallback_e:
            logger.error(f"Fallback also failed: {fallback_e}")
            raise
    except Exception as e:
        logger.error(f"Error in optimized analysis: {e}")
        logger.debug(traceback.format_exc())
        raise

def run_full_analysis():
    """Run the full analysis pipeline with preprocessing."""
    try:
        from src.analysis_pipeline import AnalysisPipeline

        logger.info("Starting full analysis pipeline...")
        pipeline = AnalysisPipeline()
        results = pipeline.run_full_analysis()

        logger.info("Analysis completed successfully!")
        return results

    except Exception as e:
        logger.error(f"Error in full analysis: {e}")
        logger.debug(traceback.format_exc())
        raise

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(
        description="Nigerian Rice Price Forecasting Analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_analysis.py --mode optimized    # Run with preprocessed data
  python run_analysis.py --mode full         # Run full pipeline with preprocessing
  python run_analysis.py --check-only        # Only check dependencies and data
        """
    )

    parser.add_argument(
        '--mode',
        choices=['optimized', 'full'],
        default='optimized',
        help='Analysis mode: optimized (uses preprocessed data) or full (includes preprocessing)'
    )

    parser.add_argument(
        '--check-only',
        action='store_true',
        help='Only check dependencies and data files, do not run analysis'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )

    args = parser.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    print("Nigerian Rice Price Forecasting - Masters Thesis")
    print("=" * 60)

    # Check dependencies
    logger.info("Checking dependencies...")
    if not check_dependencies():
        logger.error("Dependency check failed. Please install missing packages.")
        sys.exit(1)
    logger.info("✓ Dependencies check passed")

    # Check data files
    logger.info("Checking data files...")
    if not check_data_files():
        logger.error("Data files check failed. Please ensure data files are in place.")
        sys.exit(1)
    logger.info("✓ Data files check passed")

    if args.check_only:
        logger.info("Check completed successfully. System is ready for analysis.")
        return

    # Run analysis
    start_time = datetime.now()
    logger.info(f"Starting analysis at {start_time}")

    try:
        if args.mode == 'optimized':
            logger.info("Running optimized analysis (uses preprocessed data)...")
            results = run_optimized_analysis()
        else:
            logger.info("Running full analysis (includes preprocessing)...")
            results = run_full_analysis()

        end_time = datetime.now()
        duration = end_time - start_time

        logger.info(f"Analysis completed at {end_time}")
        logger.info(f"Total duration: {duration}")

        # Print summary
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY")
        print("=" * 60)

        if 'arima' in results and 'overall_metrics' in results['arima']:
            arima_rmse = results['arima']['overall_metrics']['rmse']
            print(f"ARIMA Model RMSE: {arima_rmse:.2f}")

        if 'ml' in results:
            if 'random_forest_metrics' in results['ml']:
                rf_rmse = results['ml']['random_forest_metrics']['rmse']
                print(f"Random Forest RMSE: {rf_rmse:.2f}")

            if 'xgboost_metrics' in results['ml']:
                xgb_rmse = results['ml']['xgboost_metrics']['rmse']
                print(f"XGBoost RMSE: {xgb_rmse:.2f}")

        if 'ensemble' in results and 'overall_metrics' in results['ensemble']:
            ensemble_rmse = results['ensemble']['overall_metrics']['rmse']
            print(f"Ensemble Model RMSE: {ensemble_rmse:.2f}")

        print(f"\nTotal execution time: {duration}")
        print(f"Log file: analysis.log")
        print("\nResults saved to:")
        print(f"- Processed data: {project_root}/data/processed/")
        print(f"- Model files: {project_root}/results/models/")
        print(f"- Visualizations: {project_root}/results/visualizations/")
        print(f"- Analysis results: {project_root}/results/analysis_results.json")

    except KeyboardInterrupt:
        logger.info("Analysis interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        if args.debug:
            logger.debug(traceback.format_exc())
        sys.exit(1)

if __name__ == "__main__":
    main()