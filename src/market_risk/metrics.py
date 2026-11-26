"""Statistical risk metrics for simulated portfolio losses."""

import numpy as np


def calculate_var(
    losses: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """
    Calculate empirical Value at Risk.

    Returns the confidence-level quantile of portfolio losses.
    """
    losses = _validate_losses(losses)
    _validate_confidence(confidence_level)

    return float(np.quantile(losses, confidence_level))


def calculate_cvar(
    losses: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """
    Calculate empirical Expected Shortfall (CVaR).

    Uses the average of the worst (1 - confidence_level)
    fraction of simulated losses, including fractional
    weighting at the boundary when necessary.
    """
    losses = _validate_losses(losses)
    _validate_confidence(confidence_level)

    # Sort losses from worst to best.
    sorted_losses = np.sort(losses)[::-1]

    # Number of observations represented by the tail.
    tail_count = (1.0 - confidence_level) * len(losses)

    # Include complete observations and fractional boundary.
    whole_count = int(np.floor(tail_count))
    fractional_count = tail_count - whole_count

    tail_sum = np.sum(sorted_losses[:whole_count])

    if fractional_count > 0:
        tail_sum += (
            fractional_count * sorted_losses[whole_count]
        )

    return float(tail_sum / tail_count)


def calculate_risk_metrics(
    losses: np.ndarray,
    confidence_level: float = 0.95,
) -> dict:
    """
    Calculate a comprehensive portfolio risk summary.
    """
    losses = _validate_losses(losses)
    _validate_confidence(confidence_level)

    return {
        "expected_loss": float(np.mean(losses)),
        "var": calculate_var(losses, confidence_level),
        "cvar": calculate_cvar(losses, confidence_level),
        "loss_probability": float(np.mean(losses > 0)),
        "loss_volatility": float(np.std(losses, ddof=1))
        if len(losses) > 1 else 0.0,
        "maximum_loss": float(np.max(losses)),
        "confidence_level": confidence_level,
        "n_simulations": len(losses),
    }


def _validate_losses(losses: np.ndarray) -> np.ndarray:
    """Validate and normalise a loss distribution."""
    losses = np.asarray(losses, dtype=float)

    if losses.ndim != 1 or losses.size == 0:
        raise ValueError("losses must be a non-empty 1D array")

    if not np.all(np.isfinite(losses)):
        raise ValueError("losses must contain only finite values")

    return losses


def _validate_confidence(confidence_level: float) -> None:
    """Validate the confidence level."""
    if (
        not np.isscalar(confidence_level)
        or not np.isfinite(confidence_level)
        or not 0 < confidence_level < 1
    ):
        raise ValueError("confidence_level must be between 0 and 1")
