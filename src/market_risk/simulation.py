"""Monte Carlo simulation of correlated asset prices."""

import numpy as np
from numpy.typing import NDArray


def simulate_terminal_prices(
    initial_prices: NDArray,
    expected_returns: NDArray,
    volatilities: NDArray,
    correlation_matrix: NDArray,
    horizon_years: float,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> NDArray:
    """
    Simulate correlated terminal asset prices using GBM.

    Parameters
    ----------
    initial_prices : NDArray
        Initial asset prices, shape (n_assets,).
    expected_returns : NDArray
        Annual expected returns, shape (n_assets,).
    volatilities : NDArray
        Annual asset volatilities, shape (n_assets,).
    correlation_matrix : NDArray
        Asset correlation matrix, shape (n_assets, n_assets).
    horizon_years : float
        Simulation horizon in years.
    n_simulations : int
        Number of Monte Carlo scenarios.
    seed : int | None
        Random seed for reproducibility.

    Returns
    -------
    NDArray
        Simulated terminal prices, shape (n_simulations, n_assets).
    """

    # Convert inputs into NumPy arrays.
    initial_prices = np.asarray(initial_prices, dtype=float)
    expected_returns = np.asarray(expected_returns, dtype=float)
    volatilities = np.asarray(volatilities, dtype=float)
    correlation_matrix = np.asarray(
        correlation_matrix, dtype=float
    )

    if initial_prices.ndim != 1 or initial_prices.size == 0:
        raise ValueError("initial_prices must be a non-empty 1D array")

    n_assets = initial_prices.size

    if expected_returns.shape != (n_assets,):
        raise ValueError("expected_returns must match initial_prices")

    if volatilities.shape != (n_assets,):
        raise ValueError("volatilities must match initial_prices")

    if correlation_matrix.shape != (n_assets, n_assets):
        raise ValueError("Invalid correlation matrix dimensions")

    # Validate numerical inputs.
    arrays = [
        initial_prices,
        expected_returns,
        volatilities,
        correlation_matrix,
    ]

    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("All inputs must contain finite values")

    if np.any(initial_prices <= 0):
        raise ValueError("Initial prices must be positive")

    if np.any(volatilities < 0):
        raise ValueError("Volatilities cannot be negative")

    if not np.isfinite(horizon_years) or horizon_years <= 0:
        raise ValueError("horizon_years must be positive and finite")

    if not isinstance(n_simulations, (int, np.integer)) or isinstance(
        n_simulations, (bool, np.bool_)
    ) or n_simulations < 1:
        raise ValueError("n_simulations must be a positive integer")

    # Validate correlation matrix properties.
    if not np.allclose(correlation_matrix, correlation_matrix.T):
        raise ValueError("Correlation matrix must be symmetric")

    if not np.allclose(np.diag(correlation_matrix), 1.0):
        raise ValueError("Correlation matrix diagonal must equal 1")

    if np.any(np.abs(correlation_matrix) > 1):
        raise ValueError("Correlations must be between -1 and 1")

    # Cholesky decomposition requires positive definiteness.
    try:
        cholesky = np.linalg.cholesky(correlation_matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "Correlation matrix must be positive definite"
        ) from exc

    # Create reproducible random number generator.
    rng = np.random.default_rng(seed)

    # Generate independent standard normal variables.
    independent_normals = rng.standard_normal(
        size=(n_simulations, n_assets)
    )

    # Introduce the required correlations.
    correlated_normals = independent_normals @ cholesky.T

    # Apply the exact GBM solution.
    drift = (
        expected_returns - 0.5 * volatilities**2
    ) * horizon_years

    diffusion = (
        volatilities * np.sqrt(horizon_years)
    )

    terminal_prices = initial_prices * np.exp(
        drift + diffusion * correlated_normals
    )

    return terminal_prices
