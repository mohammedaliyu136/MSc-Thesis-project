"""
Data preprocessing pipeline for Nigerian Rice Price Forecasting project
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import warnings

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.config import *
from src.utils.data_utils import *

class DataPreprocessor:
    """
    Main class for data preprocessing operations
    """
    
    def __init__(self):
        self.zone_mapping = ZONE_MAPPING
        self.min_trust_score = MIN_TRUST_SCORE
        self.min_data_coverage = MIN_DATA_COVERAGE
        
    def load_raw_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all raw datasets
        
        Returns:
            Tuple of (food_prices, exchange_rates, energy_prices)
        """
        print("Loading raw datasets...")
        
        food_prices = pd.read_csv(FOOD_PRICE_FILE)
        exchange_rates = pd.read_csv(EXCHANGE_RATE_FILE)
        energy_prices = pd.read_csv(ENERGY_FILE)
        
        print(f"Loaded {len(food_prices)} food price records")
        print(f"Loaded {len(exchange_rates)} exchange rate records")
        print(f"Loaded {len(energy_prices)} energy price records")
        
        return food_prices, exchange_rates, energy_prices
    
    def preprocess_food_prices(self, food_prices: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess food prices data
        
        Args:
            food_prices: Raw food prices DataFrame
            
        Returns:
            Preprocessed food prices DataFrame
        """
        print("Preprocessing food prices data...")
        
        # Clean state names
        food_prices = clean_state_names(food_prices)
        
        # Map states to zones
        food_prices['zone'] = food_prices['adm1_name'].apply(
            lambda x: map_state_to_zone(x, self.zone_mapping)
        )
        
        # Filter by trust score and data coverage
        filtered_data = food_prices[
            (food_prices['trust_rice'] >= self.min_trust_score) & 
            (food_prices['data_coverage'] >= self.min_data_coverage) &
            (food_prices['zone'] != 'Unknown')
        ].copy()
        
        print(f"Filtered to {len(filtered_data)} records after quality filtering")
        
        # Convert date column
        filtered_data['price_date'] = pd.to_datetime(filtered_data['price_date'])
        
        # Create temporal features
        filtered_data = create_temporal_features(filtered_data)
        
        # Add regime indicator (pre/post 2020)
        filtered_data['regime'] = (filtered_data['year'] >= 2020).astype(int)
        
        return filtered_data
    
    def create_zone_aggregates(self, food_prices: pd.DataFrame) -> pd.DataFrame:
        """
        Create zone-level aggregated rice prices
        
        Args:
            food_prices: Preprocessed food prices DataFrame
            
        Returns:
            Zone-level aggregated DataFrame
        """
        print("Creating zone-level aggregates...")
        
        # Calculate zone-level prices
        zone_prices = calculate_zone_prices(
            food_prices, 
            price_cols=['c_rice', 'o_rice', 'h_rice', 'l_rice']
        )
        
        # Create temporal features
        zone_prices = create_temporal_features(zone_prices)
        
        # Add regime indicator
        zone_prices['regime'] = (zone_prices['year'] >= 2020).astype(int)
        
        print(f"Created zone aggregates for {zone_prices['zone'].nunique()} zones")
        print(f"Date range: {zone_prices['price_date'].min()} to {zone_prices['price_date'].max()}")
        
        return zone_prices
    
    def preprocess_macro_data(self, exchange_rates: pd.DataFrame, 
                             energy_prices: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess macroeconomic data
        
        Args:
            exchange_rates: Exchange rates DataFrame
            energy_prices: Energy prices DataFrame
            
        Returns:
            Combined macro data DataFrame
        """
        print("Preprocessing macroeconomic data...")
        
        # Process exchange rates
        exchange_rates['DATES'] = pd.to_datetime(exchange_rates['DATES'])
        exchange_rates = exchange_rates.rename(columns={'DATES': 'date'})
        
        # Process energy prices
        energy_prices['DATES'] = pd.to_datetime(energy_prices['DATES'])
        energy_prices = energy_prices.rename(columns={'DATES': 'date'})
        
        # Merge macro data
        macro_data = pd.merge(
            exchange_rates[['date', 'c_exchange_rate_unofficial']], 
            energy_prices[['date', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']], 
            on='date', 
            how='outer'
        )
        
        # Create temporal features
        macro_data = create_temporal_features(macro_data, 'date')
        
        # Add regime indicator
        macro_data['regime'] = (macro_data['year'] >= 2020).astype(int)
        
        # Handle missing values
        macro_data = handle_missing_values(macro_data, method='interpolate')
        
        print(f"Combined macro data: {len(macro_data)} records")
        print(f"Date range: {macro_data['date'].min()} to {macro_data['date'].max()}")
        
        return macro_data
    
    def create_features(self, zone_prices: pd.DataFrame, 
                       macro_data: pd.DataFrame) -> pd.DataFrame:
        """
        Create engineered features
        
        Args:
            zone_prices: Zone-level rice prices
            macro_data: Macroeconomic data
            
        Returns:
            DataFrame with engineered features
        """
        print("Creating engineered features...")
        
        # Merge with macro data
        features_df = pd.merge(
            zone_prices, 
            macro_data, 
            left_on='price_date', 
            right_on='date', 
            how='left'
        )
        
        # Create lag features for rice prices
        price_cols = ['c_rice', 'o_rice', 'h_rice', 'l_rice']
        lags = [1, 3, 6, 12]
        features_df = create_lag_features(
            features_df, 
            price_cols, 
            lags, 
            group_col='zone'
        )
        
        # Create lag features for macro variables
        macro_cols = ['c_exchange_rate_unofficial', 'c_fuel_diesel', 'c_fuel_petrol_gasoline']
        features_df = create_lag_features(
            features_df, 
            macro_cols, 
            lags, 
            group_col='zone'
        )
        
        # Create rolling features
        windows = [3, 6, 12]
        features_df = create_rolling_features(
            features_df, 
            price_cols, 
            windows, 
            group_col='zone'
        )
        
        # Create cross-zone features
        features_df = self._create_cross_zone_features(features_df)
        
        # Create interaction features
        features_df = self._create_interaction_features(features_df)
        
        print(f"Created features dataset with {features_df.shape[1]} columns")
        
        return features_df
    
    def _create_cross_zone_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create cross-zone features
        
        Args:
            df: DataFrame with zone-level data
            
        Returns:
            DataFrame with cross-zone features
        """
        df = df.copy()
        
        # Calculate national average rice price
        national_avg = df.groupby('price_date')['c_rice'].mean().reset_index()
        national_avg.columns = ['price_date', 'national_avg_rice']
        df = pd.merge(df, national_avg, on='price_date', how='left')
        
        # Calculate relative price (zone price / national average)
        df['relative_rice_price'] = df['c_rice'] / df['national_avg_rice']
        
        # Calculate price spread (zone price - national average)
        df['rice_price_spread'] = df['c_rice'] - df['national_avg_rice']
        
        # Calculate zone ranking
        df['rice_price_rank'] = df.groupby('price_date')['c_rice'].rank(ascending=False)
        
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between zones and macro variables
        
        Args:
            df: DataFrame with features
            
        Returns:
            DataFrame with interaction features
        """
        df = df.copy()
        
        # Create zone dummies
        zone_dummies = pd.get_dummies(df['zone'], prefix='zone')
        df = pd.concat([df, zone_dummies], axis=1)
        
        # Create interaction terms
        if 'c_exchange_rate_unofficial' in df.columns:
            for zone in df['zone'].unique():
                zone_col = f'zone_{zone}'
                if zone_col in df.columns:
                    df[f'{zone_col}_x_exchange'] = df[zone_col] * df['c_exchange_rate_unofficial']
        
        if 'c_fuel_diesel' in df.columns:
            for zone in df['zone'].unique():
                zone_col = f'zone_{zone}'
                if zone_col in df.columns:
                    df[f'{zone_col}_x_diesel'] = df[zone_col] * df['c_fuel_diesel']
        
        return df
    
    def create_train_test_splits(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Create train/validation/test splits
        
        Args:
            df: DataFrame with all features
            
        Returns:
            Dictionary with train, validation, and test sets
        """
        print("Creating train/validation/test splits...")
        
        # Convert date strings to datetime
        train_start = pd.to_datetime(TRAIN_START)
        train_end = pd.to_datetime(TRAIN_END)
        val_start = pd.to_datetime(VAL_START)
        val_end = pd.to_datetime(VAL_END)
        test_start = pd.to_datetime(TEST_START)
        test_end = pd.to_datetime(TEST_END)
        
        # Create splits
        train_data = df[(df['price_date'] >= train_start) & (df['price_date'] <= train_end)]
        val_data = df[(df['price_date'] >= val_start) & (df['price_date'] <= val_end)]
        test_data = df[(df['price_date'] >= test_start) & (df['price_date'] <= test_end)]
        
        print(f"Train set: {len(train_data)} records ({train_data['price_date'].min()} to {train_data['price_date'].max()})")
        print(f"Validation set: {len(val_data)} records ({val_data['price_date'].min()} to {val_data['price_date'].max()})")
        print(f"Test set: {len(test_data)} records ({test_data['price_date'].min()} to {test_data['price_date'].max()})")
        
        return {
            'train': train_data,
            'validation': val_data,
            'test': test_data
        }
    
    def run_full_pipeline(self) -> Dict[str, pd.DataFrame]:
        """
        Run the complete preprocessing pipeline
        
        Returns:
            Dictionary with processed datasets
        """
        print("Starting full preprocessing pipeline...")
        
        # Load raw data
        food_prices, exchange_rates, energy_prices = self.load_raw_data()
        
        # Preprocess food prices
        processed_food = self.preprocess_food_prices(food_prices)
        
        # Create zone aggregates
        zone_prices = self.create_zone_aggregates(processed_food)
        
        # Preprocess macro data
        macro_data = self.preprocess_macro_data(exchange_rates, energy_prices)
        
        # Create features
        features_df = self.create_features(zone_prices, macro_data)
        
        # Create train/test splits
        splits = self.create_train_test_splits(features_df)
        
        # Save processed data
        self._save_processed_data(zone_prices, macro_data, features_df, splits)
        
        print("Preprocessing pipeline completed successfully!")
        
        return {
            'zone_prices': zone_prices,
            'macro_data': macro_data,
            'features': features_df,
            **splits
        }
    
    def _save_processed_data(self, zone_prices: pd.DataFrame, 
                           macro_data: pd.DataFrame, 
                           features_df: pd.DataFrame, 
                           splits: Dict[str, pd.DataFrame]):
        """
        Save processed data to files
        
        Args:
            zone_prices: Zone-level rice prices
            macro_data: Macroeconomic data
            features_df: Features DataFrame
            splits: Train/validation/test splits
        """
        print("Saving processed data...")
        
        # Save main datasets
        zone_prices.to_csv(PROCESSED_DATA_DIR / 'zone_rice_prices.csv', index=False)
        macro_data.to_csv(PROCESSED_DATA_DIR / 'macro_data.csv', index=False)
        features_df.to_csv(PROCESSED_DATA_DIR / 'features_dataset.csv', index=False)
        
        # Save splits
        for split_name, split_data in splits.items():
            split_data.to_csv(PROCESSED_DATA_DIR / f'{split_name}_data.csv', index=False)
        
        print(f"Processed data saved to {PROCESSED_DATA_DIR}")

def main():
    """
    Main function to run preprocessing pipeline
    """
    preprocessor = DataPreprocessor()
    results = preprocessor.run_full_pipeline()
    
    return results

if __name__ == "__main__":
    main()

