"""
Trading strategy implementations.
"""
import numpy as np
import pandas as pd
from typing import Optional
from .backtest_indicators import rolling_zscore, sma, rsi

def momentum_ranking_signals(
    prices: pd.DataFrame,
    lookback: int = 126,
    top_n: int = 3,
    vol_adjust: bool = True,
    vol_window: int = 20
) -> pd.DataFrame:
    """
    Generate momentum signals by ranking assets on historical returns.
    
    Args:
        prices: Price DataFrame
        lookback: Lookback period for momentum calculation
        top_n: Number of top/bottom assets to long/short
        vol_adjust: Whether to adjust momentum by volatility
        vol_window: Window for volatility calculation if vol_adjust is True
    
    Returns:
        DataFrame of target portfolio weights
    """
    rets = prices.pct_change(periods=lookback)
    
    if vol_adjust:
        # Adjust momentum by volatility
        vol = prices.pct_change().rolling(window=vol_window).std() * np.sqrt(252)
        rets = rets / vol.iloc[-1]
    
    target = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    for t in range(lookback, len(prices)):
        date = prices.index[t]
        window_ret = (prices.iloc[t] / prices.iloc[t-lookback] - 1.0)
        ranked = window_ret.dropna().sort_values(ascending=False)
        
        if len(ranked) == 0:
            continue
            
        longs = list(ranked.index[:top_n])
        shorts = list(ranked.index[-top_n:])
        
        if longs:
            target.loc[date, longs] = 1.0 / len(longs)
        if shorts:
            target.loc[date, shorts] = -1.0 / len(shorts)
            
    return target

def mean_reversion_signals(
    prices: pd.DataFrame,
    sma_window: int = 20,
    zscore_window: int = 20,
    threshold: float = 2.0,
    rsi_window: Optional[int] = None,
    rsi_thresholds: tuple[float, float] = (30, 70)
) -> pd.DataFrame:
    """
    Generate mean reversion signals using z-scores and optional RSI.
    
    Args:
        prices: Price DataFrame
        sma_window: Window for moving average
        zscore_window: Window for z-score calculation
        threshold: Z-score threshold for entry/exit
        rsi_window: Optional RSI window (if None, RSI not used)
        rsi_thresholds: (oversold, overbought) RSI thresholds
    
    Returns:
        DataFrame of target portfolio weights (market neutral)
    """
    target = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    
    # Calculate z-scores relative to moving average
    ma_df = sma(prices, sma_window)
    zscore_df = pd.DataFrame()
    
    for col in prices.columns:
        zscore_df[col] = rolling_zscore(prices[col] / ma_df[col] - 1, zscore_window)
    
    # Calculate RSI if window provided
    if rsi_window is not None:
        rsi_df = pd.DataFrame()
        for col in prices.columns:
            rsi_df[col] = rsi(prices[col], rsi_window)
    
    for date in prices.index[zscore_window:]:  # Start after warmup period
        z = zscore_df.loc[date]
        
        if rsi_window is not None:
            rsi_vals = rsi_df.loc[date]
            # Combine RSI and z-score signals
            longs = z[((z <= -threshold) & (rsi_vals <= rsi_thresholds[0]))].index.tolist()
            shorts = z[((z >= threshold) & (rsi_vals >= rsi_thresholds[1]))].index.tolist()
        else:
            # Use only z-score signals
            longs = z[z <= -threshold].index.tolist()
            shorts = z[z >= threshold].index.tolist()
        
        # Skip if we don't have both longs and shorts for market neutrality
        if not (longs and shorts):
            continue
            
        # Take min number of positions to maintain balance
        n_positions = min(len(longs), len(shorts))
        longs = longs[:n_positions]
        shorts = shorts[:n_positions]
        
        # Equal weight long/short positions
        weight = 1.0 / n_positions
        target.loc[date, longs] = weight
        target.loc[date, shorts] = -weight
    
    return target  # No need for additional normalization, already balanced
    
    return target

def combined_signal_strategy(
    prices: pd.DataFrame,
    momentum_lookback: int = 126,
    momentum_top_n: int = 3,
    mr_sma_window: int = 20,
    mr_threshold: float = 2.0,
    momentum_weight: float = 0.5
) -> pd.DataFrame:
    """
    Combine momentum and mean reversion signals with specified weights.
    
    Args:
        prices: Price DataFrame
        momentum_lookback: Lookback period for momentum
        momentum_top_n: Number of assets for momentum strategy
        mr_sma_window: SMA window for mean reversion
        mr_threshold: Z-score threshold for mean reversion
        momentum_weight: Weight of momentum strategy (1-weight for mean reversion)
    
    Returns:
        DataFrame of combined target weights
    """
    assert 0 <= momentum_weight <= 1, "Momentum weight must be between 0 and 1"
    
    mom_signals = momentum_ranking_signals(prices, momentum_lookback, momentum_top_n)
    mr_signals = mean_reversion_signals(prices, mr_sma_window, mr_sma_window, mr_threshold)
    
    # Combine signals using weighted average
    combined = momentum_weight * mom_signals + (1 - momentum_weight) * mr_signals
    
    # Normalize to maintain target leverage
    abs_sum = combined.abs().sum(axis=1).replace(0, np.nan)
    combined = combined.div(abs_sum, axis=0).fillna(0.0)
    
    return combined