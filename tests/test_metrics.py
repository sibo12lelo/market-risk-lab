import numpy as np
import pytest

from market_risk.metrics import (
    calculate_var,
    calculate_cvar,
    calculate_risk_metrics,
)


@pytest.fixture
def sample_losses():
    return np.arange(1, 101, dtype=float)


def test_var(sample_losses):
    result = calculate_var(sample_losses, 0.95)

    assert result == pytest.approx(95.05)


def test_cvar(sample_losses):
    result = calculate_cvar(sample_losses, 0.95)

    # Average of the worst five observations.
    assert result == pytest.approx(98.0)


def test_cvar_with_fractional_tail():
    losses = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    # Worst 2.5 observations: 10, 9, and half of 8.
    result = calculate_cvar(losses, 0.75)

    assert result == pytest.approx(9.2)


def test_risk_metrics(sample_losses):
    metrics = calculate_risk_metrics(sample_losses, 0.95)

    assert metrics["expected_loss"] == pytest.approx(50.5)
    assert metrics["var"] == pytest.approx(95.05)
    assert metrics["cvar"] == pytest.approx(98.0)
    assert metrics["loss_probability"] == 1.0
    assert metrics["maximum_loss"] == 100
    assert metrics["n_simulations"] == 100


def test_invalid_confidence_level(sample_losses):
    with pytest.raises(ValueError):
        calculate_var(sample_losses, 1.0)


def test_empty_losses():
    with pytest.raises(ValueError):
        calculate_risk_metrics(np.array([]))


def test_non_finite_losses():
    with pytest.raises(ValueError):
        calculate_var(np.array([1, 2, np.nan]))
