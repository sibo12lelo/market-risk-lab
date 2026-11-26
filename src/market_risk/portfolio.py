"""Portfolio valuation and loss calculations."""

import numpy as np
from numpy.typing import NDArray


def calculate_portfolio_value(
    prices: NDArray,
    quantities: NDArray,
) -> NDArray:
    """
    Calculate portfolio value across one or more scenarios.

    Parameters
    ----------
    prices : NDArray
        Asset prices. Shape (n_assets,) or
        (n_simulations, n_assets).
    quantities : NDArray
        Units held in each asset. Shape (n_assets,).

    Returns
    -------
    NDArray
        Portfolio values. Scalar for one scenario,
        or one value per simulation.
    """

    prices = np.asarray(prices, dtype=float)
    quantities = np.asarray(quantities, dtype=float)

    if quantities.ndim != 1 or quantities.size == 0:
        raise ValueError("quantities must be a non-empty 1D array")

    if prices.ndim not in (1, 2):
        raise ValueError("prices must be a 1D or 2D array")

    if prices.shape[-1] != quantities.size:
        raise ValueError("Number of assets must match quantities")

    if not np.all(np.isfinite(prices)) or not np.all(
        np.isfinite(quantities)
    ):
        raise ValueError("Prices and quantities must be finite")

    if np.any(prices < 0):
        raise ValueError("Prices cannot be negative")

    if np.any(quantities < 0):
        raise ValueError("Quantities cannot be negative")

    return np.sum(prices * quantities, axis=-1)


def calculate_portfolio_losses(
    initial_prices: NDArray,
    terminal_prices: NDArray,
    quantities: NDArray,
) -> NDArray:
    """Calculate portfolio losses across simulated scenarios."""

    initial_value = calculate_portfolio_value(
        initial_prices, quantities
    )

    terminal_values = calculate_portfolio_value(
        terminal_prices, quantities
    )

    return initial_value - terminal_values
