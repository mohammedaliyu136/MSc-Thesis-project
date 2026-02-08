"""
Memory-optimized data loading utilities for large datasets
"""

import pandas as pd
import numpy as np
from pathlib import Path
import gc
from typing import Generator, Dict, Optional, List
import logging

logger = logging.getLogger(__name__)

class ChunkedDataLoader:
    """
    Memory-efficient data loader for large datasets using chunking
    """

    def __init__(self, chunk_size: int = 10000, optimize_dtypes: bool = True):
        """
        Initialize chunked data loader

        Args:
            chunk_size: Number of rows to load per chunk
            optimize_dtypes: Whether to optimize data types to save memory
        """
        self.chunk_size = chunk_size
        self.optimize_dtypes = optimize_dtypes

    def load_csv_chunked(self, file_path: str, **kwargs) -> Generator[pd.DataFrame, None, None]:
        """
        Load CSV file in chunks to manage memory usage

        Args:
            file_path: Path to CSV file
            **kwargs: Additional arguments for pd.read_csv

        Yields:
            DataFrame chunks
        """
        logger.info(f"Loading {file_path} in chunks of {self.chunk_size:,} rows")

        try:
            # Get file size for progress estimation
            file_size = Path(file_path).stat().st_size / (1024 * 1024)  # MB
            logger.info(f"File size: {file_size:.1f} MB")

            chunk_num = 0
            total_rows = 0

            # Read in chunks
            for chunk in pd.read_csv(file_path, chunksize=self.chunk_size, **kwargs):
                chunk_num += 1
                total_rows += len(chunk)

                if self.optimize_dtypes:
                    chunk = self._optimize_dtypes(chunk)

                logger.debug(f"Processed chunk {chunk_num}: {len(chunk):,} rows "
                           f"(total: {total_rows:,} rows)")

                yield chunk

                # Force garbage collection after each chunk
                gc.collect()

        except Exception as e:
            logger.error(f"Error loading chunked data from {file_path}: {e}")
            raise

    def load_and_process_chunked(self, file_path: str,
                                process_func: callable = None,
                                **kwargs) -> pd.DataFrame:
        """
        Load CSV in chunks and apply processing function to each chunk

        Args:
            file_path: Path to CSV file
            process_func: Function to apply to each chunk
            **kwargs: Additional arguments for pd.read_csv

        Returns:
            Processed DataFrame
        """
        processed_chunks = []

        for chunk in self.load_csv_chunked(file_path, **kwargs):
            if process_func:
                chunk = process_func(chunk)
            processed_chunks.append(chunk)

        # Combine all processed chunks
        logger.info("Combining processed chunks...")
        result = pd.concat(processed_chunks, ignore_index=True)

        # Clean up memory
        del processed_chunks
        gc.collect()

        logger.info(f"Final dataset shape: {result.shape}")
        return result

    def _optimize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize DataFrame data types to reduce memory usage

        Args:
            df: DataFrame to optimize

        Returns:
            Optimized DataFrame
        """
        original_memory = df.memory_usage(deep=True).sum() / 1024**2

        for col in df.columns:
            col_type = df[col].dtype

            if col_type != 'object':
                c_min = df[col].min()
                c_max = df[col].max()

                if str(col_type)[:3] == 'int':
                    # Optimize integer types
                    if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                        df[col] = df[col].astype(np.int8)
                    elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                        df[col] = df[col].astype(np.int16)
                    elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                        df[col] = df[col].astype(np.int32)
                    elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                        df[col] = df[col].astype(np.int64)

                elif str(col_type)[:5] == 'float':
                    # Optimize float types
                    if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                        df[col] = df[col].astype(np.float32)
                    else:
                        df[col] = df[col].astype(np.float64)

            elif col_type == 'object':
                # Try to convert to category if it saves memory
                if df[col].nunique() / len(df) < 0.5:  # Less than 50% unique values
                    df[col] = df[col].astype('category')

        new_memory = df.memory_usage(deep=True).sum() / 1024**2
        memory_reduction = (original_memory - new_memory) / original_memory * 100

        logger.debug(f"Memory optimization: {original_memory:.1f}MB -> {new_memory:.1f}MB "
                    f"({memory_reduction:.1f}% reduction)")

        return df

class MemoryMonitor:
    """
    Monitor memory usage during data processing
    """

    @staticmethod
    def get_memory_usage() -> Dict[str, float]:
        """Get current memory usage statistics"""
        import psutil
        import os

        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()

        return {
            'rss_mb': memory_info.rss / 1024**2,  # Resident Set Size
            'vms_mb': memory_info.vms / 1024**2,  # Virtual Memory Size
            'percent': process.memory_percent()
        }

    @staticmethod
    def log_memory_usage(stage: str = ""):
        """Log current memory usage"""
        try:
            usage = MemoryMonitor.get_memory_usage()
            logger.info(f"Memory usage {stage}: {usage['rss_mb']:.1f}MB RSS, "
                       f"{usage['percent']:.1f}% of system")
        except ImportError:
            logger.warning("psutil not available for memory monitoring")
        except Exception as e:
            logger.warning(f"Could not get memory usage: {e}")

def optimize_features_loading(file_path: str,
                            target_zones: List[str] = None,
                            max_features: int = 50) -> pd.DataFrame:
    """
    Optimized loading of features dataset with memory management

    Args:
        file_path: Path to features CSV file
        target_zones: List of zones to load (None for all)
        max_features: Maximum number of features to load

    Returns:
        Optimized features DataFrame
    """
    logger.info("Starting optimized features loading...")
    MemoryMonitor.log_memory_usage("before loading")

    loader = ChunkedDataLoader(chunk_size=5000)

    def process_chunk(chunk):
        # Filter zones if specified
        if target_zones:
            chunk = chunk[chunk['zone'].isin(target_zones)]

        # Select important features only
        feature_cols = [col for col in chunk.columns
                       if col not in ['price_date', 'zone', 'date']]

        if len(feature_cols) > max_features:
            # Keep first N features (could be improved with feature selection)
            feature_cols = feature_cols[:max_features]

        important_cols = ['zone', 'price_date', 'c_rice'] + feature_cols
        available_cols = [col for col in important_cols if col in chunk.columns]

        return chunk[available_cols]

    # Load and process
    result = loader.load_and_process_chunked(
        file_path,
        process_func=process_chunk
    )

    MemoryMonitor.log_memory_usage("after loading")

    return result

def create_memory_efficient_splits(data: pd.DataFrame,
                                 train_end: str = '2017-12-31',
                                 val_end: str = '2019-12-31') -> Dict[str, pd.DataFrame]:
    """
    Create train/validation/test splits with memory efficiency

    Args:
        data: Full dataset
        train_end: End date for training data
        val_end: End date for validation data

    Returns:
        Dictionary with train/val/test splits
    """
    logger.info("Creating memory-efficient data splits...")

    # Convert date column
    data['price_date'] = pd.to_datetime(data['price_date'])

    # Create splits without copying entire dataset
    train_mask = data['price_date'] <= train_end
    val_mask = (data['price_date'] > train_end) & (data['price_date'] <= val_end)
    test_mask = data['price_date'] > val_end

    splits = {
        'train': data[train_mask].copy(),
        'validation': data[val_mask].copy(),
        'test': data[test_mask].copy()
    }

    # Log split sizes
    for split_name, split_data in splits.items():
        logger.info(f"{split_name.capitalize()} split: {split_data.shape}")

    return splits

if __name__ == "__main__":
    # Test the memory-optimized loader
    logging.basicConfig(level=logging.INFO)

    # Example usage
    print("Testing memory-optimized data loading...")

    loader = ChunkedDataLoader(chunk_size=1000)
    MemoryMonitor.log_memory_usage("initial")

    print("Memory-optimized loader ready for use!")