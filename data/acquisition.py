"""
Data Acquisition Module

Downloads and manages financial market data from yfinance.
Handles missing data, validates data quality, and provides
temporal train/validation/test splitting.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from pathlib import Path
from datetime import datetime
import warnings


def download_data(
    tickers: List[str],
    start_date: str,
    end_date: str,
    interval: str = "1d",
    auto_adjust: bool = True,
    progress: bool = True
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance.
    
    Args:
        tickers: List of ticker symbols (e.g., ["SPY", "TLT", "GLD"])
        start_date: Start date in "YYYY-MM-DD" format
        end_date: End date in "YYYY-MM-DD" format
        interval: Data interval ("1d", "1h", etc.)
        auto_adjust: Automatically adjust OHLC for splits and dividends
        progress: Show download progress
        
    Returns:
        MultiIndex DataFrame with (Date, Ticker) index and OHLCV columns
        
    Raises:
        ValueError: If no data is downloaded or tickers list is empty
    """
    if not tickers:
        raise ValueError("Tickers list cannot be empty")
    
    print(f"Downloading data for {len(tickers)} assets: {', '.join(tickers)}")
    print(f"Period: {start_date} to {end_date}")
    
    # Download data
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=progress,
        group_by='ticker'
    )
    
    if data.empty:
        raise ValueError(f"No data downloaded for tickers: {tickers}")
    
    # Restructure data for single vs multiple tickers
    if len(tickers) == 1:
        # Single ticker: columns are OHLCV
        data.columns = pd.MultiIndex.from_product([[tickers[0]], data.columns])
    
    # Ensure columns are (Ticker, OHLCV) format
    if not isinstance(data.columns, pd.MultiIndex):
        raise ValueError("Unexpected data format from yfinance")
    
    # Stack to get (Date, Ticker) MultiIndex with OHLCV columns
    df_list = []
    for ticker in tickers:
        ticker_data = data[ticker].copy()
        ticker_data['Ticker'] = ticker
        df_list.append(ticker_data)
    
    combined = pd.concat(df_list, keys=tickers, names=['Ticker', 'Date'])
    combined = combined.reset_index()
    combined = combined.set_index(['Date', 'Ticker'])
    
    # Sort by date and ticker
    combined = combined.sort_index()
    
    # Basic data validation
    n_rows_before = len(combined)
    combined = handle_missing_data(combined)
    n_rows_after = len(combined)
    
    if n_rows_after < n_rows_before:
        print(f"Removed {n_rows_before - n_rows_after} rows with excessive missing data")
    
    print(f"Downloaded {len(combined)} data points")
    print(f"Date range: {combined.index.get_level_values('Date').min()} to "
          f"{combined.index.get_level_values('Date').max()}")
    
    return combined


def handle_missing_data(
    data: pd.DataFrame,
    method: str = "forward_fill",
    max_consecutive_missing: int = 5
) -> pd.DataFrame:
    """
    Handle missing data in OHLCV dataset.
    
    Args:
        data: DataFrame with (Date, Ticker) MultiIndex
        method: "forward_fill", "drop", or "interpolate"
        max_consecutive_missing: Maximum consecutive NaNs before dropping ticker
        
    Returns:
        DataFrame with missing data handled
    """
    df = data.copy()
    
    # Check for missing data
    missing_pct = df.isnull().mean() * 100
    if missing_pct.max() > 0:
        print(f"Missing data detected:")
        for col in missing_pct[missing_pct > 0].index:
            print(f"  {col}: {missing_pct[col]:.2f}%")
    
    if method == "forward_fill":
        # Forward fill within each ticker
        df = df.groupby(level='Ticker').ffill()
        # Backward fill remaining NaNs (only at the start)
        df = df.groupby(level='Ticker').bfill()
        
    elif method == "drop":
        # Drop rows with any NaN
        df = df.dropna()
        
    elif method == "interpolate":
        # Linear interpolation within each ticker
        df = df.groupby(level='Ticker').apply(
            lambda x: x.interpolate(method='linear', limit=max_consecutive_missing)
        )
        # Drop remaining NaNs
        df = df.dropna()
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Validate that we still have data for all tickers
    remaining_tickers = df.index.get_level_values('Ticker').unique()
    original_tickers = data.index.get_level_values('Ticker').unique()
    
    if len(remaining_tickers) < len(original_tickers):
        dropped = set(original_tickers) - set(remaining_tickers)
        warnings.warn(f"Dropped tickers due to excessive missing data: {dropped}")
    
    return df


def split_data(
    data: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data temporally into train/validation/test sets.
    
    CRITICAL: Preserves temporal order to prevent lookahead bias.
    
    Args:
        data: DataFrame with DatetimeIndex or (Date, Ticker) MultiIndex
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"
    
    # Get unique dates
    if isinstance(data.index, pd.MultiIndex):
        dates = data.index.get_level_values('Date').unique().sort_values()
    else:
        dates = data.index.unique().sort_values()
    
    n_dates = len(dates)
    
    # Calculate split points
    train_end_idx = int(n_dates * train_ratio)
    val_end_idx = int(n_dates * (train_ratio + val_ratio))
    
    train_end_date = dates[train_end_idx]
    val_end_date = dates[val_end_idx]
    
    # Split data
    if isinstance(data.index, pd.MultiIndex):
        train = data.loc[data.index.get_level_values('Date') < train_end_date]
        val = data.loc[
            (data.index.get_level_values('Date') >= train_end_date) &
            (data.index.get_level_values('Date') < val_end_date)
        ]
        test = data.loc[data.index.get_level_values('Date') >= val_end_date]
    else:
        train = data.loc[data.index < train_end_date]
        val = data.loc[(data.index >= train_end_date) & (data.index < val_end_date)]
        test = data.loc[data.index >= val_end_date]
    
    print(f"Data split:")
    print(f"  Train: {len(train)} samples ({train_ratio*100:.1f}%)")
    print(f"  Val:   {len(val)} samples ({val_ratio*100:.1f}%)")
    print(f"  Test:  {len(test)} samples ({test_ratio*100:.1f}%)")
    
    return train, val, test


def save_data(data: pd.DataFrame, filepath: str):
    """Save DataFrame to CSV with proper formatting."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(filepath)
    print(f"Data saved to: {filepath}")


def load_data(filepath: str) -> pd.DataFrame:
    """
    Load DataFrame from CSV.
    
    Automatically detects MultiIndex and DatetimeIndex.
    """
    if not Path(filepath).exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")
    
    # Try to load with MultiIndex
    try:
        data = pd.read_csv(filepath, index_col=[0, 1], parse_dates=[0])
        print(f"Loaded data with MultiIndex from: {filepath}")
    except:
        # Fall back to single index
        data = pd.read_csv(filepath, index_col=0, parse_dates=True)
        print(f"Loaded data with single index from: {filepath}")
    
    return data


def validate_data_quality(data: pd.DataFrame, verbose: bool = True) -> bool:
    """
    Validate data quality with various checks.
    
    Checks:
    - No missing values
    - No infinite values
    - Positive prices and volumes
    - Reasonable price ranges
    - No duplicate dates
    
    Returns:
        True if all checks pass, False otherwise
    """
    checks_passed = True
    
    # Check for missing values
    if data.isnull().any().any():
        if verbose:
            print("❌ FAIL: Missing values detected")
        checks_passed = False
    elif verbose:
        print("✓ PASS: No missing values")
    
    # Check for infinite values
    if np.isinf(data.select_dtypes(include=[np.number])).any().any():
        if verbose:
            print("❌ FAIL: Infinite values detected")
        checks_passed = False
    elif verbose:
        print("✓ PASS: No infinite values")
    
    # Check for positive prices
    price_cols = [col for col in data.columns if col in ['Open', 'High', 'Low', 'Close']]
    if (data[price_cols] <= 0).any().any():
        if verbose:
            print("❌ FAIL: Non-positive prices detected")
        checks_passed = False
    elif verbose:
        print("✓ PASS: All prices are positive")
    
    # Check for positive volumes
    if 'Volume' in data.columns:
        if (data['Volume'] < 0).any():
            if verbose:
                print("❌ FAIL: Negative volumes detected")
            checks_passed = False
        elif verbose:
            print("✓ PASS: All volumes are non-negative")
    
    # Check for OHLC consistency (High >= Low, etc.)
    if all(col in data.columns for col in ['Open', 'High', 'Low', 'Close']):
        ohlc_valid = (
            (data['High'] >= data['Low']) &
            (data['High'] >= data['Open']) &
            (data['High'] >= data['Close']) &
            (data['Low'] <= data['Open']) &
            (data['Low'] <= data['Close'])
        ).all()
        
        if not ohlc_valid:
            if verbose:
                print("❌ FAIL: OHLC consistency violated (e.g., High < Low)")
            checks_passed = False
        elif verbose:
            print("✓ PASS: OHLC consistency maintained")
    
    # Check for duplicate dates
    if isinstance(data.index, pd.MultiIndex):
        duplicates = data.index.duplicated().sum()
    else:
        duplicates = data.index.duplicated().sum()
    
    if duplicates > 0:
        if verbose:
            print(f"❌ FAIL: {duplicates} duplicate index entries")
        checks_passed = False
    elif verbose:
        print("✓ PASS: No duplicate index entries")
    
    return checks_passed


# Example usage function
def prepare_dataset(
    tickers: List[str],
    start_date: str,
    end_date: str,
    save_dir: str = "./data/raw",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Complete data preparation pipeline.
    
    Downloads data, handles missing values, validates quality,
    and splits into train/val/test sets.
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Download
    data = download_data(tickers, start_date, end_date)
    
    # Validate
    print("\nValidating data quality...")
    validate_data_quality(data)
    
    # Save raw data
    save_data(data, f"{save_dir}/raw_data.csv")
    
    # Split
    train, val, test = split_data(data, train_ratio, val_ratio, test_ratio)
    
    # Save splits
    save_data(train, f"{save_dir}/train.csv")
    save_data(val, f"{save_dir}/val.csv")
    save_data(test, f"{save_dir}/test.csv")
    
    return train, val, test
