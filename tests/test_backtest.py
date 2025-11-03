"""
Unit tests for backtesting components.
"""
import pytest
import numpy as np
import pandas as pd
from src.backtest_data import generate_synthetic_prices
from src.backtest_indicators import simple_returns, sma, rolling_zscore, rsi
from src.backtest_strategies import momentum_ranking_signals, mean_reversion_signals
from src.backtest_runner import run_backtest, calculate_metrics

def test_synthetic_data_generation():
    n_days = 252
    n_assets = 5
    prices = generate_synthetic_prices(n_days=n_days, n_assets=n_assets, seed=42)
    
    assert isinstance(prices, pd.DataFrame)
    assert prices.shape == (n_days, n_assets)
    assert not prices.isna().any().any()
    assert (prices > 0).all().all()

def test_indicators():
    # Generate test data
    prices = generate_synthetic_prices(n_days=100, n_assets=3, seed=42)
    
    # Test simple returns
    rets = simple_returns(prices)
    assert rets.shape == prices.shape
    assert not rets.iloc[1:].isna().any().any()
    
    # Test SMA
    window = 20
    sma_vals = sma(prices.iloc[:, 0], window)
    assert len(sma_vals) == len(prices)
    assert not sma_vals.isna().any()
    
    # Test z-score
    zscore = rolling_zscore(prices.iloc[:, 0], window)
    assert len(zscore) == len(prices)
    assert not zscore.isna().any()
    
    # Test RSI
    rsi_vals = rsi(prices.iloc[:, 0])
    assert len(rsi_vals) == len(prices)
    assert not rsi_vals.isna().any()
    assert (rsi_vals >= 0).all() and (rsi_vals <= 100).all()

def test_momentum_strategy():
    prices = generate_synthetic_prices(n_days=252, n_assets=5, seed=42)
    lookback = 63
    top_n = 2
    
    signals = momentum_ranking_signals(prices, lookback=lookback, top_n=top_n)
    
    assert signals.shape == prices.shape
    assert not signals.isna().any().any()
    
    # Check that we have exactly top_n long and short positions when we have signals
    non_zero_days = signals.abs().sum(axis=1) > 0
    for day in signals.index[non_zero_days]:
        assert len(signals.loc[day][signals.loc[day] > 0]) == top_n
        assert len(signals.loc[day][signals.loc[day] < 0]) == top_n

def test_mean_reversion_strategy():
    prices = generate_synthetic_prices(n_days=252, n_assets=5, seed=42)
    sma_window = 20
    threshold = 2.0
    
    signals = mean_reversion_signals(
        prices,
        sma_window=sma_window,
        zscore_window=sma_window,
        threshold=threshold
    )
    
    assert signals.shape == prices.shape
    assert not signals.isna().any().any()
    
    # Check that weights sum to zero (market neutral)
    non_zero_days = signals.abs().sum(axis=1) > 0
    assert np.allclose(signals.loc[non_zero_days].sum(axis=1), 0, atol=1e-10)

def test_backtest_execution():
    prices = generate_synthetic_prices(n_days=252, n_assets=5, seed=42)
    signals = momentum_ranking_signals(prices, lookback=63, top_n=2)
    
    results = run_backtest(
        prices,
        signals,
        tc_per_trade=0.0005,
        stop_loss=0.1
    )
    
    # Check results structure
    assert len(results.returns) == len(prices)
    assert results.positions.shape == prices.shape
    assert isinstance(results.metrics, dict)
    assert "sharpe_ratio" in results.metrics
    assert "max_drawdown" in results.metrics
    
    # Check metrics are reasonable
    assert -2 <= results.metrics["sharpe_ratio"] <= 10  # allow for higher performance in synthetic data
    assert -1 <= results.metrics["max_drawdown"] <= 0  # drawdown should be negative

def test_transaction_costs():
    prices = generate_synthetic_prices(n_days=100, n_assets=3, seed=42)
    signals = momentum_ranking_signals(prices, lookback=20, top_n=1)
    
    # Run with and without transaction costs
    results_no_tc = run_backtest(prices, signals, tc_per_trade=0.0)
    results_with_tc = run_backtest(prices, signals, tc_per_trade=0.001)
    
    # Check that returns are lower with transaction costs
    assert results_with_tc.metrics["total_return"] < results_no_tc.metrics["total_return"]

def test_stop_loss():
    prices = generate_synthetic_prices(n_days=100, n_assets=3, seed=42)
    signals = momentum_ranking_signals(prices, lookback=20, top_n=1)
    
    # Run with and without stop-loss
    results_no_sl = run_backtest(prices, signals, stop_loss=None)
    results_with_sl = run_backtest(prices, signals, stop_loss=0.1)
    
    # With stop-loss, maximum position drawdown should be limited
    pos_rets = (results_with_sl.positions * prices.pct_change()).fillna(0)
    assert pos_rets.min().min() > -0.11  # allowing small buffer for price gaps

if __name__ == "__main__":
    pytest.main([__file__])