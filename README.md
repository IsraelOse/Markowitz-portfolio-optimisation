# Prophet Forecasting for Portfolio Optimisation

## Project Overview
An end-to-end machine learning project that forecasts stock and asset prices using Facebook/Meta Prophet time series forecasting model, then applies Markowitz portfolio optimisation to rebalance portfolios based on these forecasts.

_(Needless to say it's for illustrative purposes and not financial advice)._

**Live results**: GitHub Actions runs the pipeline every day (scheduled for 9am UTC, though GitHub often starts it later). The results are shown at [iooanalytics.com/forecasts](https://iooanalytics.com/forecasts/).


## Rebuild in progress

The project is being rebuilt as five forecasting models that share one portfolio model, tested with
simulated $100,000 accounts. It grew out of a group study,
[Robust Portfolio Optimization](https://github.com/IsraelOse/robust-portfolio-optimization).

- [The portfolio model](docs/MODEL.md): variables, objective and constraints
- [Model 1 results](docs/models/model-1.md): Prophet earned no trust, and the portfolio rules reduced risk
- [Decision records](docs/decisions): why things are built this way
- `scripts/run_model1.cmd`: tunes Model 1 on 2016 to 2022 prices. On other systems, run
  `poetry run python -m scripts.backtest_model1`

The coding was done with help from AI. The sections below describe the first version, which is
still live.

## Components

### 1. Prophet (Time Series Forecasting)

**What is Prophet?**

Prophet is Facebook's open-source time series forecasting tool designed for business forecasting. It handles trends, seasonality, and holidays automatically, making it robust and easy to use for forecasting time series data.

**How It Works in This Project:**

- Input: Historical price time series with datetime index
- Model: Prophet fits additive components (trend, seasonality, holidays)
- Output: Forecasted prices for each asset in the portfolio for the next trading day. Prophet's curve can sit away from the latest price, so only its movement to the next trading day is used, applied to the latest price
- Training: The model fits to historical price data and generates one-step-ahead forecasts

### 2. Markowitz Portfolio Optimisation

**What is Markowitz Portfolio Optimisation?**

Markowitz portfolio optimisation also known as Modern Portfolio Theory (MPT), is a mathematical framework for constructing optimal portfolios. Developed by Harry Markowitz in 1952, it balances the trade-off between expected returns and risk.

**Key Concepts:**

- **Expected Return**: The weighted average of expected returns of individual assets
- **Risk (Volatility)**: Measured as the standard deviation of portfolio returns
- **Correlation**: How assets move relative to each other
- **Efficient Frontier**: The set of optimal portfolios offering the highest expected return for a given level of risk

**The Optimisation Problem:**

```
Maximize: μᵀw - (λ/2)(wᵀΣw)

Subject to:
- Σwᵢ = 1 (weights sum to 1)
- wᵢ ≥ 0 (long-only portfolio, optional)
- Additional constraints (sector limits, etc.)
```

Where:
- `μ` = vector of expected returns (from Prophet price forecasts)
- `Σ` = covariance matrix of asset returns
- `w` = portfolio weights
- `λ` = risk aversion parameter (configurable in `src/settings.py`)

**How It Works in This Project:**

1. **Input**: Forecasted returns (derived from Prophet price predictions) for each asset
2. **Risk Estimation**: Historical covariance matrix calculated from asset returns
3. **Optimisation**: Solves for optimal weights that maximise risk-adjusted returns using SciPy's SLSQP solver
4. **Output**: Recommended portfolio allocation (weights for each asset)
5. **Rebalancing**: Portfolio is rebalanced based on these optimal weights

## Project Workflow

```
Historical Data Extraction
    ↓
Data Preprocessing
    ↓
Prophet Model Training
    ↓
Price Forecasting
    ↓
Markowitz Optimisation
    ↓
Optimal Portfolio Weights
    ↓
Results Saved to Supabase
    ↓
forecasts.json Published for iooanalytics.com
```
## Installation

### Standard Installation

```bash
# Install dependencies using Poetry
make install-dev

# Or manually
poetry install
```

### Requirements

- Python 3.12+
  - I recommend installing through [PyEnv](https://github.com/pyenv/pyenv)
  - PyEnv can be installed through [Brew](https://brew.sh/).
- Poetry
  - [Basic usage](https://python-poetry.org/docs/basic-usage/)
- CircleCI account
  - [Setup guide](https://circleci.com/blog/setting-up-continuous-integration-with-github/)
- Supabase account and project
  - [Starting guide](https://supabase.com/docs/guides/getting-started)

## Usage

### Basic Usage

```bash
poetry run python -m src.main
```

Or using the Makefile:

```bash
make run
```

### Configuration

Edit `src/settings.py` to customise:

- **Portfolio Tickers**: Modify `PORTFOLIO_TICKERS` list
- **Risk Aversion**: Adjust `RISK_AVERSION` (higher = more risk averse)
- **Minimum Allocation**: Change `MINIMUM_ALLOCATION` (minimum weight per asset)
- **Date Range**: Update `START_DATE` and `END_DATE` for historical data

Example:

```python
# src/settings.py
PORTFOLIO_TICKERS = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN"]
RISK_AVERSION = 3 
MINIMUM_ALLOCATION = 0.05 
START_DATE = "2024-01-01"
```

### Programmatic Usage

```python
from src.main import run_optimisation

result = run_optimisation(
    tickers=["AAPL", "MSFT", "GOOGL"],
    start_date="2024-01-01",
    end_date="2024-12-31"
)

print(f"Optimal Weights: {result['weights']}")
print(f"Predicted Returns: {result['predicted_returns']}")
print(f"Prediction Date: {result['prediction_date']}")
```

### Running the Streamlit Dashboard

The Streamlit dashboard reads from Supabase to display historical predictions, portfolio weights, and performance metrics:

```bash
poetry run streamlit run src/streamlit_app.py
```

Or using the Makefile:

```bash
make dashboard
```

The dashboard allows you to:
- View portfolio weights and predictions for any date
- Analyse individual stock performance over time
- Compare predicted vs actual prices
- Track prediction accuracy metrics

**Note:** The dashboard requires Supabase to be configured and populated with data from previous optimization runs.

