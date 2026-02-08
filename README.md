# Nigerian Rice Price Forecasting - Masters Thesis

This project implements a comprehensive rice price forecasting system for Nigeria using multiple modeling approaches including ARIMA, Random Forest, and XGBoost models.

## Project Structure

```
├── config/                 # Configuration files
│   └── config.py          # Main configuration settings
├── data/                  # Data directories
│   ├── raw/              # Original datasets
│   ├── processed/        # Cleaned and processed data
│   └── external/         # Additional external data
├── src/                  # Source code
│   ├── data/            # Data processing modules
│   ├── models/          # Model implementations
│   ├── utils/           # Utility functions
│   └── analysis_pipeline.py  # Main analysis pipeline
├── notebooks/            # Jupyter notebooks for exploration
├── results/             # Analysis results
│   ├── models/          # Trained model files
│   ├── forecasts/       # Forecast outputs
│   ├── metrics/         # Evaluation metrics
│   └── visualizations/  # Generated plots and charts
├── main.py              # Main execution script
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Features

### Data Processing
- **Geographic Processing**: Maps Nigerian states to 6 geopolitical zones
- **Data Quality Assessment**: Filters data based on trust scores and coverage
- **Feature Engineering**: Creates temporal, lagged, and interaction features
- **Macro Data Integration**: Combines rice prices with exchange rates and energy prices

### Modeling Approaches
1. **ARIMA Models**: Individual zone ARIMA models with seasonal components
2. **Random Forest**: Tree-based ensemble method with feature selection
3. **XGBoost**: Gradient boosting with hyperparameter optimization
4. **Ensemble Methods**: Combines all models for improved accuracy

### Evaluation Framework
- **Comprehensive Metrics**: RMSE, MAE, MAPE, directional accuracy
- **Zone-Specific Analysis**: Performance evaluation by geopolitical zone
- **Time Period Analysis**: Comparison across stable vs volatile periods
- **Statistical Testing**: Diebold-Mariano tests for model comparison

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd nigerian-rice-forecasting
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Ensure data files are in the `data/raw/` directory:
   - `food_price_data2.csv`
   - `filtered_exchange_rate_df.csv`
   - `filtered_energy.csv`

## Usage

### Quick Start
Run the complete analysis pipeline:
```bash
python main.py
```

### Step-by-Step Execution
1. **Data Exploration**: Run the Jupyter notebook for initial data analysis
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

2. **Data Preprocessing**: Process and clean the data
```python
from src.data.preprocessing import DataPreprocessor
preprocessor = DataPreprocessor()
processed_data = preprocessor.run_full_pipeline()
```

3. **Model Training**: Train individual models
```python
from src.models.arima_models import ARIMAEnsemble
from src.models.ml_models import MLEnsemble

# ARIMA models
arima_ensemble = ARIMAEnsemble(zones)
arima_ensemble.fit_all(data)

# ML models
ml_ensemble = MLEnsemble(zones)
ml_ensemble.fit_all(data)
```

## Data Requirements

### Input Data
- **Food Prices**: Monthly rice prices by state with trust scores
- **Exchange Rates**: Monthly USD/NGN exchange rates
- **Energy Prices**: Monthly diesel and petrol prices

### Data Quality Filters
- Minimum trust score: 0.7
- Minimum data coverage: 0.5
- Geographic coverage: All 6 geopolitical zones

## Model Configuration

### ARIMA Parameters
- Auto-parameter selection using AIC/BIC
- Seasonal components (12-month cycle)
- Exogenous variables: exchange rates, energy prices

### Machine Learning Parameters
- **Random Forest**: 100-300 trees, max depth 10-20
- **XGBoost**: Learning rate 0.01-0.2, max depth 3-10
- **Feature Selection**: Top 20 features using F-test

### Train/Validation/Test Split
- **Training**: 2007-2017 (11 years)
- **Validation**: 2018-2019 (2 years)
- **Test**: 2020-2024 (5 years)

## Results

The analysis generates:
- **Model Performance Metrics**: RMSE, MAE, MAPE by zone and time period
- **Feature Importance**: Most predictive variables for each model
- **Visualizations**: Time series plots, performance comparisons, residual analysis
- **Forecasts**: Future price predictions with confidence intervals

## Output Files

- `results/analysis_results.json`: Complete analysis results
- `results/visualizations/`: Generated plots and charts
- `results/models/`: Trained model files
- `data/processed/`: Cleaned and processed datasets

## Academic Standards

This project follows academic research standards:
- **Reproducibility**: All random seeds set for consistent results
- **Documentation**: Comprehensive docstrings and comments
- **Validation**: Proper train/validation/test splits
- **Statistical Rigor**: Significance testing and confidence intervals

## Dependencies

- pandas >= 2.1.4
- numpy >= 1.24.3
- matplotlib >= 3.7.2
- seaborn >= 0.12.2
- scikit-learn >= 1.3.2
- statsmodels >= 0.14.0
- xgboost >= 2.0.2
- pmdarima (for auto-ARIMA)

## License

This project is developed for academic research purposes as part of a Masters thesis.

## Contact

For questions or issues, please contact the project maintainer.

---

*This project implements the technical foundation for a Masters thesis on Nigerian rice price forecasting using reliable, academically rigorous methods.*

