import numpy as np
import pytest

from market_risk.portfolio import (
    calculate_portfolio_value,
    calculate_portfolio_losses,
)


def test_single_portfolio_value():
    prices = np.array([100, 200, 150])
    quantities = np.array([100, 50, 100])

    value = calculate_portfolio_value(prices, quantities)

    assert value == 35000


def test_multiple_portfolio_values():
    prices = np.array([
        [100, 200, 150],
        [110, 190, 160],
    ])

    quantities = np.array([100, 50, 100])

    values = calculate_portfolio_value(prices, quantities)

    np.testing.assert_allclose(values, [35000, 36500])


def test_portfolio_losses():
    initial = np.array([100, 200])
    terminal = np.array([
        [90, 180],
        [110, 220],
    ])
    quantities = np.array([10, 5])

    losses = calculate_portfolio_losses(
        initial, terminal, quantities
    )

    np.testing.assert_allclose(losses, [200, -200])


def test_invalid_quantity_shape():
    with pytest.raises(ValueError):
        calculate_portfolio_value(
            np.array([100, 200]),
            np.array([[10, 20]]),
        )


def test_negative_quantities():
    with pytest.raises(ValueError):
        calculate_portfolio_value(
            np.array([100, 200]),
            np.array([10, -20]),
        )
