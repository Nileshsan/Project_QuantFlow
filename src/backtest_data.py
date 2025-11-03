"""
Data loading and synthetic data generation utilities.
"""
from typing import Optional
import numpy as np
import pandas as pd
import yfinance as yf

def load_prices_from_csv(path: str, date_col='Date', ticker_col='Ticker', price_col='Close') -> pd.DataFrame:
    """
    Load price data from CSV file in long format and pivot to wide format.
    
    Args:
        path: Path to CSV file
        date_col: Name of date column
        ticker_col: Name of ticker column
        price_col: Name of price column
    
    Returns:
        DataFrame with dates as index and tickers as columns
    """
    df = pd.read_csv(path, parse_dates=[date_col])
    df = df[[date_col, ticker_col, price_col]].dropna()
    pivot = df.pivot(index=date_col, columns=ticker_col, values=price_col)
    pivot.sort_index(inplace=True)
    return pivot

def load_prices_from_yahoo(tickers: list[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Load adjusted close prices from Yahoo Finance.
    
    Args:
        tickers: List of ticker symbols
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
    
    Returns:
        DataFrame with dates as index and tickers as columns
    """
    data = pd.DataFrame()
    for ticker in tickers:
        try:
            stock = yf.download(ticker, start=start_date, end=end_date, progress=False)
            data[ticker] = stock['Adj Close']
        except Exception as e:
            print(f"Error downloading {ticker}: {e}")
    return data

def generate_synthetic_prices(
    n_days: int = 252*3,
    n_assets: int = 10,
    seed: Optional[int] = 42,
    mu: float = 0.05,
    sigma: float = 0.2,
    trend_strength: float = 0.0,
    mean_reversion_strength: float = 0.0
) -> pd.DataFrame:
    """
    Generate synthetic price data using Geometric Brownian Motion with optional trend and mean reversion.
    
    Args:
        n_days: Number of trading days
        n_assets: Number of assets
        seed: Random seed
        mu: Annual drift (return)
        sigma: Annual volatility
        trend_strength: Strength of trend component (0 to 1)
        mean_reversion_strength: Strength of mean reversion (0 to 1)
    
    Returns:
        DataFrame with synthetic price data
    """
    rng = np.random.default_rng(seed)
    dt = 1/252
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n_days)
    
    # Initialize prices
    S0 = 100.0 * np.ones(n_assets)
    prices = np.zeros((n_days, n_assets))
    prices[0, :] = S0
    
    # Generate price paths
    for t in range(1, n_days):
        # Random component (GBM)
        z = rng.standard_normal(n_assets)
        gbm = np.exp((mu - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*z)
        
        # Trend component
        if trend_strength > 0:
            trend = 1 + trend_strength * (prices[t-1] / S0 - 1)
        else:
            trend = 1
            
        # Mean reversion component
        if mean_reversion_strength > 0:
            reversion = 1 - mean_reversion_strength * (prices[t-1] / S0 - 1)
        else:
            reversion = 1
            
        # Combine components
        prices[t] = prices[t-1] * gbm * trend * reversion
    
    cols = [f"Asset_{i}" for i in range(n_assets)]
    return pd.DataFrame(prices, index=dates, columns=cols)