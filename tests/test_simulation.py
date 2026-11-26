import numpy as np
import pytest

from market_risk import simulate_terminal_prices


@pytest.fixture
def sample_inputs():
    return {
        "initial_prices": np.array([100.0, 200.0, 150.0]),
        "expected_returns": np.array([0.10, 0.08, 0.12]),
        "volatilities": np.array([0.20, 0.15, 0.25]),
        "correlation_matrix": np.array([
            [1.0, 0.6, 0.2],
            [0.6, 1.0, 0.4],
            [0.2, 0.4, 1.0],
        ]),
        "horizon_years": 1.0,
    }


def test_output_shape(sample_inputs):
    prices = simulate_terminal_prices(
        **sample_inputs,
        n_simulations=1000,
        seed=42,
    )

    assert prices.shape == (1000, 3)


def test_prices_are_positive(sample_inputs):
    prices = simulate_terminal_prices(
        **sample_inputs,
        n_simulations=1000,
        seed=42,
    )

    assert np.all(prices > 0)


def test_reproducibility(sample_inputs):
    prices_1 = simulate_terminal_prices(
        **sample_inputs,
        n_simulations=1000,
        seed=42,
    )

    prices_2 = simulate_terminal_prices(
        **sample_inputs,
        n_simulations=1000,
        seed=42,
    )

    np.testing.assert_array_equal(prices_1, prices_2)


def test_zero_volatility(sample_inputs):
    inputs = sample_inputs.copy()
    inputs["volatilities"] = np.zeros(3)

    prices = simulate_terminal_prices(
        **inputs,
        n_simulations=100,
        seed=42,
    )

    expected = (
        inputs["initial_prices"]
        * np.exp(inputs["expected_returns"])
    )

    np.testing.assert_allclose(
        prices,
        np.tile(expected, (100, 1)),
    )


def test_simulated_correlation(sample_inputs):
    inputs = sample_inputs.copy()

    prices = simulate_terminal_prices(
        **inputs,
        n_simulations=30_000,
        seed=42,
    )

    # Recover the standardised Brownian shocks.
    log_returns = np.log(
        prices / inputs["initial_prices"]
    )

    standardised_shocks = (
        log_returns
        - (
            inputs["expected_returns"]
            - 0.5 * inputs["volatilities"]**2
        )
    ) / inputs["volatilities"]

    simulated_corr = np.corrcoef(
        standardised_shocks,
        rowvar=False,
    )

    np.testing.assert_allclose(
        simulated_corr,
        inputs["correlation_matrix"],
        atol=0.02,
    )


def test_invalid_initial_prices(sample_inputs):
    inputs = sample_inputs.copy()
    inputs["initial_prices"] = np.array([100, -200, 150])

    with pytest.raises(ValueError):
        simulate_terminal_prices(**inputs)


def test_invalid_correlation_matrix(sample_inputs):
    inputs = sample_inputs.copy()
    inputs["correlation_matrix"] = np.array([
        [1.0, 0.9, 0.9],
        [0.9, 1.0, -0.9],
        [0.9, -0.9, 1.0],
    ])

    with pytest.raises(ValueError):
        simulate_terminal_prices(**inputs)
