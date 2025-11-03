from setuptools import setup, find_packages

setup(
    name="project_quantflow",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "matplotlib>=3.4.0",
        "numba>=0.54.0",
        "yfinance>=0.1.63",
        "pytest>=6.2.5",
        "pytest-cov>=2.12.0"
    ],
    author="Quant Finance Project",
    description="A Python package for quantitative finance strategies and backtesting",
    python_requires=">=3.8",
)