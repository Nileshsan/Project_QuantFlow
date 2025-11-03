# Project QuantFlow 📈

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Testing](https://img.shields.io/badge/Tests-Passing-brightgreen)
![Status](https://img.shields.io/badge/Status-Beta-yellow)

A professional-grade quantitative trading platform implementing systematic trading strategies with advanced backtesting capabilities. Built with Python, it offers high-performance strategy development, testing, and analysis tools for quantitative researchers and traders.

![Strategy Performance Example](https://raw.githubusercontent.com/username/Project_QuantFlow/main/docs/images/strategy_performance.png)

## 🚀 Features

### Core Capabilities
- 📊 **Data Management**
  - CSV and Yahoo Finance data integration
  - Synthetic data generation for testing
  - Real-time data stream support
  - Custom data source integration

- 💹 **Trading Strategies**
  - Momentum trading (ranking-based)
  - Mean-reversion (statistical arbitrage)
  - Combined strategy framework
  - Custom strategy development toolkit

- 🔄 **Backtesting Engine**
  - High-performance vectorized backtesting
  - Transaction cost modeling
  - Stop-loss implementation
  - Position sizing and risk management

### Analysis Tools
- 📉 **Performance Metrics**
  - Sharpe & Sortino ratios
  - Maximum drawdown analysis
  - Win rate and hit ratio
  - Attribution analysis

- 🎯 **Risk Management**
  - Position sizing rules
  - Portfolio optimization
  - Risk factor analysis
  - Exposure monitoring

- 🔍 **Optimization**
  - Parameter grid search
  - Walk-forward optimization
  - Market regime analysis
  - Cross-validation framework

## 🛠️ Installation

```bash
# Clone the repository
git clone https://github.com/username/Project_QuantFlow.git
cd Project_QuantFlow

# Create and activate virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Unix or MacOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## 📖 Quick Start

### Basic Usage
```python
from src.backtest_data import generate_synthetic_prices
from src.backtest_strategies import momentum_ranking_signals
from src.backtest_runner import run_backtest, plot_backtest_results

# Generate or load price data
prices = generate_synthetic_prices(
    n_days=252,  # One trading year
    n_assets=10,
    mu=0.08,     # 8% annual return
    sigma=0.2    # 20% annual volatility
)

# Create strategy signals
signals = momentum_ranking_signals(
    prices,
    lookback=63,   # 3-month lookback
    top_n=2        # Long top 2, short bottom 2
)

# Run backtest
results = run_backtest(
    prices,
    signals,
    tc_per_trade=0.0005  # 5 bps transaction cost
)

# Display results
print("Strategy Performance:")
for metric, value in results.metrics.items():
    print(f"{metric}: {value:.4f}")

# Plot results
plot_backtest_results(results)
```

### Running Examples
```bash
# Run example strategies
python examples/run_example.py

# Run tests
pytest tests/test_backtest.py -v
```

## 📁 Project Structure

```
Project_QuantFlow/
├── src/                    # Core package code
│   ├── backtest_data.py      # Data handling
│   ├── backtest_indicators.py # Technical indicators
│   ├── backtest_strategies.py # Trading strategies
│   └── backtest_runner.py     # Backtesting engine
├── tests/                  # Unit tests
├── examples/               # Example scripts
├── docs/                  # Documentation
├── requirements.txt       # Dependencies
└── setup.py              # Package configuration
```

## 📊 Example Results

### Momentum Strategy Performance
```
Total Return: 31.08%
Annualized Return: 60.15%
Sharpe Ratio: 3.87
Maximum Drawdown: -5.66%
```

### Mean Reversion Strategy Performance
```
Total Return: 25.43%
Annualized Return: 48.92%
Sharpe Ratio: 2.95
Maximum Drawdown: -7.82%
```

## 🔧 Advanced Configuration

### Strategy Parameters
```python
# Momentum Strategy Configuration
momentum_params = {
    'lookback': 126,      # 6-month lookback
    'top_n': 3,          # Number of positions
    'vol_adjust': True,   # Volatility adjustment
    'vol_window': 20     # Volatility window
}

# Mean Reversion Configuration
mean_rev_params = {
    'sma_window': 20,
    'zscore_window': 20,
    'threshold': 2.0,
    'rsi_window': 14
}
```

### Risk Management Settings
```python
risk_params = {
    'stop_loss': 0.1,     # 10% stop-loss
    'position_size': 0.1,  # 10% position size
    'max_leverage': 1.0    # No leverage
}
```

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Testing

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_backtest.py

# Run with coverage report
pytest --cov=src tests/
```

## 📚 Documentation

Full documentation is available at [project_quantflow.readthedocs.io](https://project_quantflow.readthedocs.io/)

### Key Concepts
- [Strategy Development Guide](docs/strategy_development.md)
- [Backtesting Best Practices](docs/backtesting.md)
- [Risk Management Framework](docs/risk_management.md)
- [Performance Analysis](docs/performance_analysis.md)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Inspired by academic research in quantitative finance
- Built with modern Python tools and libraries
- Thanks to the open-source quant finance community

## 📧 Contact

Project Link: [https://github.com/username/Project_QuantFlow](https://github.com/username/Project_QuantFlow)

## ⚠️ Disclaimer

This software is for educational and research purposes only. It is not financial advice and should not be used for actual trading without proper risk management and testing.