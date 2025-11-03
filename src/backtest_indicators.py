"""
Technical indicators for trading strategies.
"""
import numpy as np
import pandas as pd

def simple_returns(prices: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """
    Calculate simple returns over specified periods.
    
    Args:
        prices: Price DataFrame
        periods: Number of periods for return calculation
    
    Returns:
        DataFrame of returns
    """
    return prices.pct_change(periods=periods).fillna(0.0)

def log_returns(prices: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """
    Calculate logarithmic returns over specified periods.
    
    Args:
        prices: Price DataFrame
        periods: Number of periods for return calculation
    
    Returns:
        DataFrame of log returns
    """
    return np.log(prices / prices.shift(periods)).fillna(0.0)

def sma(series: pd.Series, window: int) -> pd.Series:
    """
    Calculate Simple Moving Average.
    
    Args:
        series: Price series
        window: Window size for moving average
    
    Returns:
        Series of moving averages
    """
    return series.rolling(window=window, min_periods=1).mean()

def ema(series: pd.Series, window: int) -> pd.Series:
    """
    Calculate Exponential Moving Average.
    
    Args:
        series: Price series
        window: Window size for moving average
    
    Returns:
        Series of exponential moving averages
    """
    return series.ewm(span=window, min_periods=1, adjust=False).mean()

def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """
    Calculate rolling z-score (normalized deviation from mean).
    
    Args:
        series: Price or returns series
        window: Lookback window
    
    Returns:
        Series of z-scores
    """
    roll_mean = series.rolling(window=window, min_periods=1).mean()
    roll_std = series.rolling(window=window, min_periods=1).std(ddof=0)
    z = (series - roll_mean) / roll_std.replace(0, np.nan)
    return z.fillna(0.0)

def rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """
    Calculate Relative Strength Index.
    
    Args:
        prices: Price series
        window: RSI window
    
    Returns:
        Series of RSI values
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50.0)  # Center RSI at 50 when undefined

def bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2.0) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    Calculate Bollinger Bands.
    
    Args:
        prices: Price series
        window: Window for moving average
        num_std: Number of standard deviations for bands
    
    Returns:
        Tuple of (lower band, middle band, upper band)
    """
    middle = sma(prices, window)
    std = prices.rolling(window=window).std(ddof=0)
    upper = middle + (std * num_std)
    lower = middle - (std * num_std)
    return lower, middle, upper

def momentum_scores(prices: pd.DataFrame, lookback: int) -> pd.Series:
    """
    Calculate momentum scores based on lookback period returns.
    
    Args:
        prices: Price DataFrame
        lookback: Lookback period in days
    
    Returns:
        Series of momentum scores
    """
    return prices.pct_change(periods=lookback).iloc[-1]

def rolling_volatility(returns: pd.DataFrame, window: int = 20, annualize: bool = True) -> pd.DataFrame:
    """
    Calculate rolling volatility.
    
    Args:
        returns: Returns DataFrame
        window: Rolling window size
        annualize: Whether to annualize volatility
    
    Returns:
        DataFrame of rolling volatilities
    """
    vol = returns.rolling(window=window, min_periods=1).std(ddof=0)
    if annualize:
        vol *= np.sqrt(252)  # Annualize assuming daily data
    return vol