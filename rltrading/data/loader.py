"""Data loading utilities."""

import pandas as pd
import yfinance as yf
from typing import List
from datetime import datetime


def load_market_data(
    symbols: List[str],
    start_date: str,
    end_date: str
) -> pd.DataFrame:
    """
    Download market data from Yahoo Finance.
    
    Returns: MultiIndex DataFrame (Date, Symbol)
    """
    data_frames = []
    
    for symbol in symbols:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        df['Symbol'] = symbol
        df['Returns'] = df['Close'].pct_change()
        df['Rolling_Std'] = df['Returns'].rolling(20).std()
        df['Close_Normalized'] = (df['Close'] - df['Close'].mean()) / df['Close'].std()
        
        # Technical indicators (simple)
        df['RSI'] = compute_rsi(df['Close'])
        df['MACD'] = df['Close'].ewm(span=12).mean() - df['Close'].ewm(span=26).mean()
        
        df = df.reset_index()
        data_frames.append(df)
    
    # Combine
    combined = pd.concat(data_frames, ignore_index=True)
    combined = combined.set_index(['Date', 'Symbol'])
    
    return combined.fillna(0)


def compute_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI indicator."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def split_data(
    data: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
):
    """Split data into train/val/test chronologically."""
    dates = data.index.get_level_values('Date').unique().sort_values()
    n = len(dates)
    
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_dates = dates[:train_end]
    val_dates = dates[train_end:val_end]
    test_dates = dates[val_end:]
    
    train_data = data.loc[data.index.get_level_values('Date').isin(train_dates)]
    val_data = data.loc[data.index.get_level_values('Date').isin(val_dates)]
    test_data = data.loc[data.index.get_level_values('Date').isin(test_dates)]
    
    return train_data, val_data, test_data
