"""
Data Preprocessing Module

Handles feature engineering including:
- Price normalization (z-score using training statistics only)
- Returns computation (log returns)
- Technical indicators (RSI, MACD, Bollinger Bands)
- Rolling statistics (volatility, etc.)

CRITICAL: All normalization uses training set statistics to prevent lookahead bias.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple
import pandas_ta as ta
import warnings


class DataPreprocessor:
    """
    Preprocess financial data for trading environment.
    
    Maintains training set statistics for normalization to prevent lookahead bias.
    """
    
    def __init__(self, lookback_window: int = 20):
        """
        Args:
            lookback_window: Window size for rolling statistics
        """
        self.lookback_window = lookback_window
        self.normalization_stats: Optional[Dict[str, Tuple[float, float]]] = None
        self.is_fitted = False
        
    def fit(self, train_data: pd.DataFrame):
        """
        Compute normalization statistics from training data.
        
        Args:
            train_data: Training DataFrame with OHLCV columns
        """
        # Compute mean and std for each numeric column
        self.normalization_stats = {}
        
        numeric_cols = train_data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col != 'Volume':  # Don't normalize volume differently
                mean = train_data[col].mean()
                std = train_data[col].std()
                self.normalization_stats[col] = (mean, std)
        
        self.is_fitted = True
        print(f"Preprocessor fitted on {len(train_data)} training samples")
        
    def compute_returns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute log returns for each asset.
        
        Args:
            data: DataFrame with Close prices
            
        Returns:
            DataFrame with added 'Returns' column
        """
        df = data.copy()
        
        if isinstance(df.index, pd.MultiIndex):
            # MultiIndex: compute returns within each ticker
            df['Returns'] = df.groupby(level='Ticker')['Close'].apply(
                lambda x: np.log(x / x.shift(1))
            )
        else:
            # Single index
            df['Returns'] = np.log(df['Close'] / df['Close'].shift(1))
        
        # Fill first NaN with 0
        df['Returns'] = df['Returns'].fillna(0)
        
        return df
    
    def normalize_features(
        self,
        data: pd.DataFrame,
        features_to_normalize: Optional[list] = None
    ) -> pd.DataFrame:
        """
        Z-score normalization using training set statistics.
        
        Args:
            data: DataFrame to normalize
            features_to_normalize: List of columns to normalize (default: OHLC)
            
        Returns:
            DataFrame with normalized features
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before normalization")
        
        df = data.copy()
        
        if features_to_normalize is None:
            features_to_normalize = ['Open', 'High', 'Low', 'Close']
        
        for col in features_to_normalize:
            if col in self.normalization_stats:
                mean, std = self.normalization_stats[col]
                if std > 0:
                    df[f'{col}_Normalized'] = (df[col] - mean) / std
                else:
                    warnings.warn(f"Zero std for {col}, skipping normalization")
                    df[f'{col}_Normalized'] = df[col] - mean
        
        return df
    
    def compute_technical_indicators(
        self,
        data: pd.DataFrame,
        indicators: Optional[list] = None
    ) -> pd.DataFrame:
        """
        Compute technical indicators using pandas_ta.
        
        Args:
            data: DataFrame with OHLCV columns
            indicators: List of indicators to compute (default: RSI, MACD, BBands)
            
        Returns:
            DataFrame with added technical indicator columns
        """
        df = data.copy()
        
        if indicators is None:
            indicators = ['rsi', 'macd', 'bbands']
        
        # Process each ticker separately if MultiIndex
        if isinstance(df.index, pd.MultiIndex):
            results = []
            for ticker in df.index.get_level_values('Ticker').unique():
                ticker_data = df.xs(ticker, level='Ticker')
                ticker_data = self._compute_indicators_single(ticker_data, indicators)
                results.append(ticker_data)
            df = pd.concat(results, keys=df.index.get_level_values('Ticker').unique(),
                          names=['Ticker', 'Date'])
            df = df.swaplevel().sort_index()
        else:
            df = self._compute_indicators_single(df, indicators)
        
        return df
    
    def _compute_indicators_single(
        self,
        data: pd.DataFrame,
        indicators: list
    ) -> pd.DataFrame:
        """Compute indicators for a single ticker/DataFrame."""
        df = data.copy()
        
        for indicator in indicators:
            if indicator.lower() == 'rsi':
                df['RSI'] = ta.rsi(df['Close'], length=14)
                
            elif indicator.lower() == 'macd':
                macd = ta.macd(df['Close'])
                if macd is not None:
                    df['MACD'] = macd['MACD_12_26_9']
                    df['MACD_Signal'] = macd['MACDs_12_26_9']
                    df['MACD_Hist'] = macd['MACDh_12_26_9']
                    
            elif indicator.lower() == 'bbands':
                bbands = ta.bbands(df['Close'], length=20)
                if bbands is not None:
                    df['BBL'] = bbands['BBL_20_2.0']  # Lower band
                    df['BBM'] = bbands['BBM_20_2.0']  # Middle band
                    df['BBU'] = bbands['BBU_20_2.0']  # Upper band
                    df['BBB'] = bbands['BBB_20_2.0']  # Bandwidth
                    df['BBP'] = bbands['BBP_20_2.0']  # Percent B
                    
            elif indicator.lower() == 'atr':
                df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
                
            elif indicator.lower() == 'adx':
                adx = ta.adx(df['High'], df['Low'], df['Close'])
                if adx is not None:
                    df['ADX'] = adx['ADX_14']
        
        return df
    
    def compute_rolling_statistics(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling statistics (mean, std, etc.).
        
        Args:
            data: DataFrame with Returns column
            
        Returns:
            DataFrame with rolling statistics
        """
        df = data.copy()
        
        if isinstance(df.index, pd.MultiIndex):
            # Compute within each ticker
            df['Rolling_Mean'] = df.groupby(level='Ticker')['Returns'].transform(
                lambda x: x.rolling(window=self.lookback_window, min_periods=1).mean()
            )
            df['Rolling_Std'] = df.groupby(level='Ticker')['Returns'].transform(
                lambda x: x.rolling(window=self.lookback_window, min_periods=1).std()
            )
        else:
            df['Rolling_Mean'] = df['Returns'].rolling(
                window=self.lookback_window, min_periods=1
            ).mean()
            df['Rolling_Std'] = df['Returns'].rolling(
                window=self.lookback_window, min_periods=1
            ).std()
        
        # Fill NaNs from insufficient window
        df['Rolling_Std'] = df['Rolling_Std'].fillna(0)
        
        return df
    
    def preprocess(
        self,
        data: pd.DataFrame,
        compute_indicators: bool = True,
        normalize: bool = True
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline.
        
        Args:
            data: Raw OHLCV DataFrame
            compute_indicators: Whether to compute technical indicators
            normalize: Whether to normalize features
            
        Returns:
            Fully preprocessed DataFrame
        """
        df = data.copy()
        
        # 1. Compute returns
        df = self.compute_returns(df)
        
        # 2. Compute rolling statistics
        df = self.compute_rolling_statistics(df)
        
        # 3. Compute technical indicators
        if compute_indicators:
            df = self.compute_technical_indicators(df)
        
        # 4. Normalize features
        if normalize and self.is_fitted:
            df = self.normalize_features(df)
        
        # Drop NaN rows (from rolling windows at start)
        initial_len = len(df)
        df = df.dropna()
        dropped = initial_len - len(df)
        
        if dropped > 0:
            print(f"Dropped {dropped} rows with NaN values (from rolling windows)")
        
        return df


def create_preprocessor(
    train_data: pd.DataFrame,
    lookback_window: int = 20,
    use_technical_indicators: bool = True
) -> DataPreprocessor:
    """
    Factory function to create and fit a preprocessor.
    
    Args:
        train_data: Training data for fitting normalization
        lookback_window: Window size for rolling statistics
        use_technical_indicators: Whether to compute technical indicators
        
    Returns:
        Fitted DataPreprocessor instance
    """
    preprocessor = DataPreprocessor(lookback_window=lookback_window)
    preprocessor.fit(train_data)
    
    print(f"Created preprocessor with lookback_window={lookback_window}")
    print(f"Technical indicators: {'enabled' if use_technical_indicators else 'disabled'}")
    
    return preprocessor
