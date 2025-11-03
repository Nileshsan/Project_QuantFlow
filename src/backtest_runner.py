"""
Backtesting engine and performance metrics.
"""
import numpy as np
import pandas as pd
from numba import njit
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

@dataclass
class BacktestResults:
    """Container for backtest results."""
    returns: pd.Series
    positions: pd.DataFrame
    metrics: Dict[str, float]
    trade_log: Optional[pd.DataFrame] = None

@njit
def _simulate_pnl_numba(
    returns_arr: np.ndarray,
    weights_arr: np.ndarray,
    tc_per_trade: float,
    stop_loss: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Numba-accelerated portfolio simulation with optional stop-loss.
    
    Args:
        returns_arr: (T, N) array of asset returns
        weights_arr: (T, N) array of target weights
        tc_per_trade: Transaction cost per trade as fraction
        stop_loss: Optional stop-loss threshold as positive fraction
        
    Returns:
        Tuple of (portfolio returns, actual weights after stop-loss)
    """
    T, N = returns_arr.shape
    port_rets = np.zeros(T)
    actual_weights = np.zeros_like(weights_arr)
    prev_w = np.zeros(N)
    
    if stop_loss is None:
        stop_loss = 1.0  # No stop loss
    
    # Track asset prices relative to entry
    entry_prices = np.ones(N)
    current_prices = np.ones(N)
    
    for t in range(T):
        w = weights_arr[t].copy()
        
        # Update prices and check stop-loss
        if stop_loss < 1.0:
            for i in range(N):
                current_prices[i] *= (1 + returns_arr[t, i])
                if prev_w[i] != 0 and w[i] != 0:  # Position being held
                    if current_prices[i] / entry_prices[i] <= (1 - stop_loss):
                        w[i] = 0  # Stop out
                elif prev_w[i] == 0 and w[i] != 0:  # New position
                    entry_prices[i] = current_prices[i]
        
        # Calculate turnover and costs
        turnover = 0.0
        for i in range(N):
            turnover += abs(w[i] - prev_w[i])
        cost = tc_per_trade * turnover
        
        # Calculate portfolio return
        port_ret = 0.0
        for i in range(N):
            port_ret += w[i] * returns_arr[t, i]
        port_rets[t] = port_ret - cost
        
        prev_w = w.copy()
        actual_weights[t] = w
        
    return port_rets, actual_weights

def calculate_metrics(returns: pd.Series, risk_free_rate: float = 0.0) -> Dict[str, float]:
    """
    Calculate performance metrics from return series.
    
    Args:
        returns: Series of portfolio returns
        risk_free_rate: Annual risk-free rate
        
    Returns:
        Dictionary of metrics
    """
    cum_ret = (1 + returns).prod() - 1
    n_years = len(returns) / 252
    
    # Return metrics
    ann_return = (1 + cum_ret)**(1/n_years) - 1 if n_years > 0 else np.nan
    
    # Risk metrics
    vol = returns.std() * np.sqrt(252)
    sharpe = (ann_return - risk_free_rate) / vol if vol > 0 else 0
    sortino = (ann_return - risk_free_rate) / (returns[returns < 0].std() * np.sqrt(252)) if len(returns[returns < 0]) > 0 else np.nan
    
    # Drawdown metrics
    cum = (1 + returns).cumprod()
    peak = cum.expanding(min_periods=1).max()
    drawdown = (cum - peak) / peak
    max_dd = drawdown.min()
    
    return {
        "total_return": cum_ret,
        "annualized_return": ann_return,
        "annualized_volatility": vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": abs(ann_return / max_dd) if max_dd != 0 else np.nan
    }

def run_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    tc_per_trade: float = 0.0005,
    stop_loss: Optional[float] = None,
    risk_free_rate: float = 0.0
) -> BacktestResults:
    """
    Run backtest with target weights and optional stop-loss.
    
    Args:
        prices: Asset price DataFrame
        target_weights: Target portfolio weights
        tc_per_trade: Transaction cost per trade
        stop_loss: Optional stop-loss threshold
        risk_free_rate: Annual risk-free rate for Sharpe calculation
        
    Returns:
        BacktestResults object with returns, positions, and metrics
    """
    returns = prices.pct_change().fillna(0.0)
    
    # Run simulation
    port_rets, actual_weights = _simulate_pnl_numba(
        returns.values,
        target_weights.values,
        tc_per_trade,
        stop_loss
    )
    
    # Convert results to pandas
    port_returns = pd.Series(port_rets, index=prices.index)
    positions = pd.DataFrame(actual_weights, index=prices.index, columns=prices.columns)
    
    # Calculate metrics
    metrics = calculate_metrics(port_returns, risk_free_rate)
    
    # Add turnover metrics
    daily_turnover = np.abs(positions.diff()).sum(axis=1)
    metrics["avg_daily_turnover"] = daily_turnover.mean()
    metrics["annualized_turnover"] = daily_turnover.mean() * 252
    
    return BacktestResults(
        returns=port_returns,
        positions=positions,
        metrics=metrics
    )

def analyze_strategy_regimes(
    returns: pd.Series,
    market_returns: pd.Series,
    regime_threshold: float = 0.0
) -> pd.DataFrame:
    """
    Analyze strategy performance in different market regimes.
    
    Args:
        returns: Strategy returns
        market_returns: Market benchmark returns
        regime_threshold: Return threshold for up/down market classification
        
    Returns:
        DataFrame with regime analysis
    """
    # Classify market regimes
    up_market = market_returns > regime_threshold
    down_market = market_returns <= regime_threshold
    
    # Calculate regime metrics
    regimes = {
        "up_market": returns[up_market],
        "down_market": returns[down_market]
    }
    
    regime_stats = {}
    for regime_name, regime_rets in regimes.items():
        if len(regime_rets) > 0:
            regime_stats[regime_name] = {
                "mean_return": regime_rets.mean() * 252,
                "volatility": regime_rets.std() * np.sqrt(252),
                "win_rate": (regime_rets > 0).mean(),
                "num_periods": len(regime_rets)
            }
    
    return pd.DataFrame(regime_stats).T

def plot_backtest_results(results: BacktestResults) -> None:
    """
    Plot backtest results including cumulative returns, drawdowns, and rolling metrics.
    Requires matplotlib.
    """
    import matplotlib.pyplot as plt
    
    # Create subplots
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12))
    
    # Plot cumulative returns
    cum_rets = (1 + results.returns).cumprod()
    cum_rets.plot(ax=ax1, title="Cumulative Returns")
    ax1.set_ylabel("Portfolio Value")
    
    # Plot drawdowns
    peak = cum_rets.expanding(min_periods=1).max()
    drawdown = (cum_rets - peak) / peak
    drawdown.plot(ax=ax2, title="Drawdowns")
    ax2.set_ylabel("Drawdown")
    
    # Plot rolling Sharpe ratio (1-year)
    rolling_sharpe = (
        results.returns.rolling(252).mean() /
        results.returns.rolling(252).std()
    ) * np.sqrt(252)
    rolling_sharpe.plot(ax=ax3, title="Rolling 1-Year Sharpe Ratio")
    ax3.set_ylabel("Sharpe Ratio")
    
    plt.tight_layout()
    plt.show()