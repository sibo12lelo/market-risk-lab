# Market Risk Lab

Market Risk Lab simulates correlated asset prices and summarizes the resulting portfolio loss distribution. The calculation engine is stored in src/market_risk; the Streamlit dashboard calls that engine for simulation, valuation, and risk metrics.

## Run the dashboard

From the project directory:

    cd /Users/sibo/market-risk-lab
    source .venv/bin/activate
    streamlit run app/dashboard.py

If you are setting up the environment for the first time, install the project and development dependencies first:

    python -m pip install -e ".[dev]"

The dashboard lets you set asset prices, unit positions or target portfolio weights, annual expected returns and volatilities, the correlation matrix, horizon, scenario count, confidence level, and random seed. Weight inputs must sum to 100%. Choose the display currency that matches your asset price inputs; the dashboard formats values in that currency but does not convert between currencies.

## Model and metrics

For each asset, the engine uses the exact terminal-price solution for geometric Brownian motion:

$$
S(T) = S(0) \exp\left(\left(\mu - \frac{\sigma^2}{2}\right)T + \sigma\sqrt{T} Z\right)
$$


Here, μ is the annual expected return, σ is annual volatility, T is the horizon in years, and the vector of standard-normal shocks Z uses the entered correlation matrix. The matrix must be symmetric, have ones on its diagonal, and be positive definite because the simulation applies a Cholesky transformation.

Portfolio loss is initial portfolio value minus terminal portfolio value. Positive values are losses and negative values are gains. Value at Risk (VaR) is the selected quantile of simulated losses. Conditional Value at Risk (CVaR), also called expected shortfall, is the average of the worst tail of losses beyond that quantile. Both are empirical estimates and can vary with the simulation count and assumptions. A fixed random seed reproduces a run.

## Tests

Run the existing test suite with:

    python -m pytest
