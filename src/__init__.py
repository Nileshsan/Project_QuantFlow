"""
Package initialization.
"""
from .backtest_data import (
    load_prices_from_csv,
    load_prices_from_yahoo,
    generate_synthetic_prices
)
from .backtest_indicators import (
    simple_returns,
    log_returns,
    sma,
    ema,
    rolling_zscore,
    rsi,
    bollinger_bands,
    momentum_scores,
    rolling_volatility
)
from .backtest_strategies import (
    momentum_ranking_signals,
    mean_reversion_signals,
    combined_signal_strategy
)
from .backtest_runner import (
    run_backtest,
    BacktestResults,
    analyze_strategy_regimes,
    plot_backtest_results
)

__version__ = "0.1.0"