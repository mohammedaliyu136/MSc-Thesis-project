"""
Optimized main execution script for Nigerian Rice Price Forecasting project
"""

import sys
from pathlib import Path
import warnings

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from src.analysis_pipeline_optimized import OptimizedAnalysisPipeline

warnings.filterwarnings('ignore')

def main():
    """
    Main function to run the complete analysis
    """
    print("Nigerian Rice Price Forecasting - Masters Thesis")
    print("=" * 60)
    print("This script runs the optimized analysis pipeline including:")
    print("1. Loading preprocessed data")
    print("2. ARIMA model development and evaluation")
    print("3. Machine learning model development (Random Forest, XGBoost)")
    print("4. Ensemble model creation and evaluation")
    print("5. Comprehensive visualization and reporting")
    print("=" * 60)
    
    # Initialize and run analysis pipeline
    pipeline = OptimizedAnalysisPipeline()
    
    try:
        results = pipeline.run_full_analysis()
        
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY")
        print("=" * 60)
        
        # Print summary of results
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
        
        print("\nResults and visualizations saved to:")
        print(f"- Processed data: {project_root}/data/processed/")
        print(f"- Model files: {project_root}/results/models/")
        print(f"- Visualizations: {project_root}/results/visualizations/")
        print(f"- Analysis results: {project_root}/results/analysis_results.json")
        
        print("\nAnalysis completed successfully!")
        
    except Exception as e:
        print(f"Error running analysis: {e}")
        print("Please check the error message and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main()
