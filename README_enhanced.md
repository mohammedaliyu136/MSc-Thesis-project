# Nigerian Rice Price Forecasting - Masters Thesis

A comprehensive forecasting system for Nigerian rice prices using advanced time series and machine learning models across Nigeria's six geopolitical zones.

## Overview

This project implements a robust forecasting framework that combines ARIMA time series models with machine learning approaches (Random Forest and XGBoost) to predict rice prices across Nigerian geopolitical zones. The system includes comprehensive data preprocessing, feature engineering, model evaluation, and ensemble methods.

## Key Features

- **Multi-model Approach**: ARIMA, Random Forest, XGBoost, and ensemble methods
- **Geopolitical Zone Analysis**: Separate models for Nigeria's 6 zones
- **Comprehensive Evaluation**: Multiple metrics including RMSE, MAE, MAPE, directional accuracy
- **Automated Pipeline**: End-to-end processing from raw data to predictions
- **Robust Error Handling**: Graceful fallbacks and detailed logging
- **Academic Standards**: Reproducible research with proper documentation

## Quick Start

### Prerequisites

- Python 3.8 or higher
- Required packages (see requirements.txt)

### Installation

1. Clone or download the project
2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Check system readiness:
```bash
python run_analysis.py --check-only
```

4. Run the analysis:
```bash
# Use preprocessed data (faster)
python run_analysis.py --mode optimized

# Full pipeline with preprocessing
python run_analysis.py --mode full
```

## Project Structure

```
project/
├── data/
│   ├── raw/              # Original datasets
│   ├── processed/        # Cleaned and processed data
│   └── external/         # Additional macro-economic data
├── src/
│   ├── models/
│   │   ├── arima_models.py    # ARIMA model implementations
│   │   └── ml_models.py       # ML model implementations
│   ├── utils/
│   │   ├── data_utils.py      # Data processing utilities
│   │   └── evaluation.py     # Model evaluation functions
│   ├── data/
│   │   └── preprocessing.py   # Data preprocessing pipeline
│   ├── analysis_pipeline.py           # Full analysis pipeline
│   └── analysis_pipeline_optimized.py # Optimized pipeline
├── config/
│   └── config.py         # Configuration settings
├── results/
│   ├── models/           # Saved model files
│   ├── visualizations/   # Generated plots
│   └── analysis_results.json # Results summary
├── notebooks/            # Jupyter notebooks for exploration
├── main.py              # Original main script
├── main_optimized.py    # Optimized main script
├── run_analysis.py      # Enhanced main script with CLI
└── requirements.txt     # Python dependencies
```

## Usage

### Command Line Interface

The enhanced `run_analysis.py` script provides several options:

```bash
# Run optimized analysis (recommended)
python run_analysis.py --mode optimized

# Run full analysis with preprocessing
python run_analysis.py --mode full

# Check dependencies and data files only
python run_analysis.py --check-only

# Enable debug logging
python run_analysis.py --debug
```

### Programmatic Usage

```python
from src.analysis_pipeline_optimized import OptimizedAnalysisPipeline

# Initialize and run pipeline
pipeline = OptimizedAnalysisPipeline()
results = pipeline.run_full_analysis()

# Access results
arima_rmse = results['arima']['overall_metrics']['rmse']
ml_rmse = results['ml']['random_forest_metrics']['rmse']
```

## Data Requirements

The system expects the following data files in `data/raw/`:

- `food_price_data2.csv`: Nigerian food price data
- `filtered_exchange_rate_df.csv`: Exchange rate data
- `filtered_energy.csv`: Energy price data

## Model Components

### ARIMA Models
- Individual SARIMAX models for each zone
- Automatic parameter selection with pmdarima
- Exogenous variables support (exchange rates, energy prices)
- Comprehensive diagnostics and validation

### Machine Learning Models
- **Random Forest**: Ensemble of decision trees with feature selection
- **XGBoost**: Gradient boosting with optimized hyperparameters
- Time series cross-validation
- Feature importance analysis

### Ensemble Methods
- Weighted combination of ARIMA and ML predictions
- Performance-based weight optimization
- Zone-specific ensemble strategies

## Evaluation Framework

The system provides comprehensive evaluation metrics:

- **Accuracy Metrics**: RMSE, MAE, MAPE, SMAPE
- **Directional Accuracy**: Percentage of correct trend predictions
- **Statistical Tests**: Theil's U statistic, Diebold-Mariano test
- **Zone-specific Analysis**: Performance by geopolitical zone
- **Time Period Analysis**: Stable vs. volatile period performance

## Geopolitical Zones

The analysis covers Nigeria's six geopolitical zones:

1. **North Central**: FCT, Benue, Kogi, Kwara, Nasarawa, Niger, Plateau
2. **North East**: Adamawa, Bauchi, Borno, Gombe, Taraba, Yobe
3. **North West**: Jigawa, Kaduna, Kano, Katsina, Kebbi, Sokoto, Zamfara
4. **South East**: Abia, Anambra, Ebonyi, Enugu, Imo
5. **South South**: Akwa Ibom, Bayelsa, Cross River, Delta, Edo, Rivers
6. **South West**: Ekiti, Lagos, Ogun, Ondo, Osun, Oyo

## Output and Results

### Generated Files

- **Models**: Serialized model objects for future use
- **Visualizations**: Time series plots, performance comparisons, feature importance
- **Metrics**: Comprehensive evaluation results in CSV and JSON formats
- **Logs**: Detailed execution logs for debugging and monitoring

### Key Outputs

- Zone-specific price forecasts
- Model performance rankings
- Feature importance analysis
- Policy-relevant insights and recommendations

## Troubleshooting

### Common Issues

1. **Missing Dependencies**: Run `python run_analysis.py --check-only`
2. **Data File Errors**: Ensure all required CSV files are in `data/raw/`
3. **Memory Issues**: Use optimized mode for large datasets
4. **Model Convergence**: Check logs for specific model issues

### Performance Optimization

- Use `--mode optimized` for faster execution
- Reduce hyperparameter grid size in model files
- Enable parallel processing where available

## Academic Use

This codebase is designed for academic research and supports:

- Reproducible results with fixed random seeds
- Comprehensive documentation and methodology
- Statistical rigor with proper validation
- Clear separation of concerns for easy modification

## Contributing

When modifying the code:

1. Follow existing code style and documentation standards
2. Add appropriate error handling and logging
3. Update tests and validation
4. Maintain academic rigor and reproducibility

## License

This project is for academic and research purposes.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review log files for detailed error information
3. Ensure all dependencies are properly installed

---

*This project implements the technical foundation for a Masters thesis on Nigerian rice price forecasting using reliable, academically rigorous methods.*