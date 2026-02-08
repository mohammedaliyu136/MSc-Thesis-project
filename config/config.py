"""
Configuration file for Nigerian Rice Price Forecasting project
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
FORECASTS_DIR = RESULTS_DIR / "forecasts"
METRICS_DIR = RESULTS_DIR / "metrics"

# Data file paths
FOOD_PRICE_FILE = RAW_DATA_DIR / "food_price_data2.csv"
EXCHANGE_RATE_FILE = RAW_DATA_DIR / "filtered_exchange_rate_df.csv"
ENERGY_FILE = RAW_DATA_DIR / "filtered_energy.csv"

# Nigerian geopolitical zones mapping
ZONE_MAPPING = {
    'North Central': ['Benue', 'Kogi', 'Kwara', 'Nasarawa', 'Niger', 'Plateau', 'FCT'],
    'North East': ['Adamawa', 'Bauchi', 'Borno', 'Gombe', 'Taraba', 'Yobe'],
    'North West': ['Kaduna', 'Kano', 'Katsina', 'Kebbi', 'Sokoto', 'Zamfara', 'Jigawa'],
    'South East': ['Abia', 'Anambra', 'Ebonyi', 'Enugu', 'Imo'],
    'South South': ['Akwa Ibom', 'Bayelsa', 'Cross River', 'Delta', 'Edo', 'Rivers'],
    'South West': ['Ekiti', 'Lagos', 'Ogun', 'Ondo', 'Osun', 'Oyo']
}

# Model parameters
RANDOM_STATE = 42
TRAIN_START = '2007-01-01'
TRAIN_END = '2017-12-31'
VAL_START = '2018-01-01'
VAL_END = '2019-12-31'
TEST_START = '2020-01-01'
TEST_END = '2024-12-31'

# Feature engineering parameters
LAG_PERIODS = [1, 3, 6, 12]  # Lag periods for features
ROLLING_WINDOWS = [3, 6, 12]  # Rolling window sizes
MAX_FEATURES = 50  # Maximum number of features to use

# Data quality thresholds
MIN_TRUST_SCORE = 0.7
MIN_DATA_COVERAGE = 0.5

# Visualization settings
PLOT_STYLE = 'seaborn-v0_8'  # Updated for newer matplotlib versions
FIGURE_SIZE = (12, 8)
DPI = 300

# Model training settings
CV_FOLDS = 3  # Number of cross-validation folds
MAX_ITER = 1000  # Maximum iterations for convergence
N_JOBS = -1  # Use all available cores

# Create directories if they don't exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, EXTERNAL_DATA_DIR, 
                 RESULTS_DIR, MODELS_DIR, FORECASTS_DIR, METRICS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

