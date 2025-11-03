"""
Example script demonstrating strategy backtesting.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Add parent directory to Python path to import from package
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.backtest_data import generate_synthetic_prices, load_prices_from_yahoo
from src.backtest_strategies import momentum_ranking_signals, mean_reversion_signals, combined_signal_strategy
from src.backtest_runner import run_backtest, plot_backtest_results

def run_momentum_example():
    # Generate synthetic data
    print("Generating synthetic price data...")
    prices = generate_synthetic_prices(
        n_days=252*3,  # 3 years
        n_assets=10,
        seed=42,
        mu=0.08,  # 8% annual drift
        sigma=0.2  # 20% annual vol
    )
    
    # Create momentum strategy
    print("\nRunning momentum strategy backtest...")
    mom_signals = momentum_ranking_signals(
        prices,
        lookback=126,  # 6-month lookback
        top_n=3,
        vol_adjust=True
    )
    
    # Run backtest
    results = run_backtest(
        prices,
        mom_signals,
        tc_per_trade=0.0005,  # 5bps transaction cost
        stop_loss=0.1  # 10% stop-loss
    )
    
    # Print metrics
    print("\nMomentum Strategy Performance:")
    for metric, value in results.metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Plot results
    plot_backtest_results(results)

def run_mean_reversion_example():
    print("\nRunning mean-reversion strategy backtest...")
    # Use same synthetic data but with mean-reversion parameters
    prices = generate_synthetic_prices(
        n_days=252*3,
        n_assets=10,
        seed=42,
        mean_reversion_strength=0.2
    )
    
    # Create mean-reversion strategy
    mr_signals = mean_reversion_signals(
        prices,
        sma_window=20,
        zscore_window=20,
        threshold=2.0,
        rsi_window=14
    )
    
    # Run backtest
    results = run_backtest(
        prices,
        mr_signals,
        tc_per_trade=0.0005
    )
    
    # Print metrics
    print("\nMean-Reversion Strategy Performance:")
    for metric, value in results.metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Plot results
    plot_backtest_results(results)

def run_real_data_example():
    # Download some real stock data
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META']
    end_date = pd.Timestamp.today()
    start_date = end_date - pd.DateOffset(years=3)
    
    print(f"\nDownloading data for {tickers}...")
    prices = load_prices_from_yahoo(tickers, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))
    
    # Run combined strategy
    print("\nRunning combined strategy backtest on real data...")
    combined_signals = combined_signal_strategy(
        prices,
        momentum_lookback=126,
        momentum_top_n=2,
        mr_sma_window=20,
        mr_threshold=2.0,
        momentum_weight=0.5
    )
    
    results = run_backtest(
        prices,
        combined_signals,
        tc_per_trade=0.0005
    )
    
    # Print metrics
    print("\nCombined Strategy Performance (Real Data):")
    for metric, value in results.metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Plot results
    plot_backtest_results(results)

if __name__ == "__main__":
    # Run all examples
    run_momentum_example()
    run_mean_reversion_example()
    run_real_data_example()