"""Interactive Streamlit dashboard for the Market Risk Lab engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from market_risk import (
    calculate_portfolio_losses,
    calculate_portfolio_value,
    calculate_risk_metrics,
    simulate_terminal_prices,
)


st.set_page_config(
    page_title="Market Risk Lab",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem;}
      [data-testid="stMetric"] {
        background: #f5f7fb;
        border: 1px solid #e5eaf2;
        border-radius: 12px;
        padding: 1rem 1.1rem;
      }
      [data-testid="stMetricLabel"] {color: #526178;}
      [data-testid="stMetricValue"] {color: #172b4d;}
      div[data-testid="stFormSubmitButton"] button {
        border-radius: 8px;
        font-weight: 650;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


ASSET_NAMES = ["Asset A", "Asset B", "Asset C", "Asset D", "Asset E"]
DEFAULT_PRICES = [100.0, 200.0, 150.0, 95.0, 70.0]
DEFAULT_UNITS = [100.0, 50.0, 100.0, 75.0, 60.0]
DEFAULT_RETURNS = [10.0, 8.0, 12.0, 6.0, 9.0]
DEFAULT_VOLS = [20.0, 15.0, 25.0, 18.0, 22.0]
CURRENCY_SYMBOLS = {"USD": "$", "ZAR": "R ", "EUR": "€", "GBP": "£"}


def _default_assets(asset_count: int, position_mode: str) -> pd.DataFrame:
    """Build a balanced, editable starter portfolio."""
    if position_mode == "Target weights (%)":
        positions = [round(100.0 / asset_count, 2)] * asset_count
        positions[-1] = round(100.0 - sum(positions[:-1]), 2)
    else:
        positions = DEFAULT_UNITS[:asset_count]

    return pd.DataFrame(
        {
            "Asset": ASSET_NAMES[:asset_count],
            "Price": DEFAULT_PRICES[:asset_count],
            "Units" if position_mode == "Units held" else "Weight (%)": positions,
            "Expected return (%)": DEFAULT_RETURNS[:asset_count],
            "Volatility (%)": DEFAULT_VOLS[:asset_count],
        }
    )


def _default_correlation_table(asset_count: int) -> pd.DataFrame:
    """Create a valid starter correlation matrix with named rows."""
    names = ASSET_NAMES[:asset_count]
    matrix = np.full((asset_count, asset_count), 0.30, dtype=float)
    np.fill_diagonal(matrix, 1.0)
    frame = pd.DataFrame(matrix, columns=names)
    frame.insert(0, "Asset", names)
    return frame


def _prepare_inputs(
    asset_table: pd.DataFrame,
    correlation_table: pd.DataFrame,
    position_mode: str,
    horizon_years: float,
    n_simulations: int,
    confidence_level: float,
    seed: int,
    target_portfolio_value: float | None,
) -> dict[str, object]:
    """Validate UI values and translate them into engine inputs."""
    position_column = "Units" if position_mode == "Units held" else "Weight (%)"
    required_columns = [
        "Asset",
        "Price",
        position_column,
        "Expected return (%)",
        "Volatility (%)",
    ]
    if not all(column in asset_table.columns for column in required_columns):
        raise ValueError("The asset table is incomplete. Refresh it and try again.")

    names = asset_table["Asset"].astype(str).tolist()
    if len(names) < 2 or len(names) > 5:
        raise ValueError("Choose between 2 and 5 assets.")
    if len(set(names)) != len(names):
        raise ValueError("Asset names must be unique.")

    def values(column: str) -> np.ndarray:
        return pd.to_numeric(asset_table[column], errors="coerce").to_numpy(dtype=float)

    prices = values("Price")
    positions = values(position_column)
    expected_returns = values("Expected return (%)") / 100.0
    volatilities = values("Volatility (%)") / 100.0

    numeric_arrays = [prices, positions, expected_returns, volatilities]
    if not all(np.all(np.isfinite(array)) for array in numeric_arrays):
        raise ValueError("Enter a finite number in every asset field.")
    if np.any(prices <= 0):
        raise ValueError("Every asset price must be greater than zero.")
    if np.any(positions < 0):
        raise ValueError("Positions cannot be negative; short positions are not supported.")
    if np.any(expected_returns < -1.0) or np.any(expected_returns > 1.0):
        raise ValueError("Annual expected returns must be between -100% and 100%.")
    if np.any(volatilities < 0) or np.any(volatilities > 3.0):
        raise ValueError("Annual volatility must be between 0% and 300%.")

    if position_mode == "Target weights (%)":
        if not np.isclose(np.sum(positions), 100.0, atol=0.05):
            raise ValueError("Target weights must add up to 100%.")
        if target_portfolio_value is None or not np.isfinite(target_portfolio_value):
            raise ValueError("Enter a valid target portfolio value.")
        if target_portfolio_value <= 0:
            raise ValueError("Target portfolio value must be greater than zero.")
        quantities = target_portfolio_value * (positions / 100.0) / prices
    else:
        quantities = positions

    if not np.any(quantities > 0):
        raise ValueError("Add a positive position to at least one asset.")
    initial_value = float(calculate_portfolio_value(prices, quantities))
    if not np.isfinite(initial_value) or initial_value <= 0:
        raise ValueError("The portfolio value must be greater than zero.")

    correlation_columns = names
    if not all(column in correlation_table.columns for column in correlation_columns):
        raise ValueError("The correlation matrix is incomplete. Refresh it and try again.")
    correlations = correlation_table[correlation_columns].to_numpy(dtype=float)
    if correlations.shape != (len(names), len(names)) or not np.all(np.isfinite(correlations)):
        raise ValueError("Enter a finite correlation for every cell.")
    if not np.allclose(correlations, correlations.T, atol=1e-8):
        raise ValueError("The correlation matrix must be symmetric.")
    if not np.allclose(np.diag(correlations), 1.0, atol=1e-8):
        raise ValueError("The diagonal of the correlation matrix must contain only 1.00.")
    if np.any(np.abs(correlations) > 1.0):
        raise ValueError("Correlations must be between -1.00 and 1.00.")

    if not np.isfinite(horizon_years) or not 0.01 <= horizon_years <= 30:
        raise ValueError("The horizon must be between 0.01 and 30 years.")
    if not isinstance(n_simulations, (int, np.integer)) or not 1_000 <= n_simulations <= 500_000:
        raise ValueError("Use between 1,000 and 500,000 simulations.")
    if not np.isfinite(confidence_level) or not 0.90 <= confidence_level <= 0.999:
        raise ValueError("Confidence must be between 90.0% and 99.9%.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("The random seed must be a non-negative 32-bit integer.")

    return {
        "names": names,
        "prices": prices,
        "quantities": quantities,
        "expected_returns": expected_returns,
        "volatilities": volatilities,
        "correlations": correlations,
        "initial_value": initial_value,
    }


def _money(value: float, symbol: str) -> str:
    if value < 0:
        return f"-{symbol}{abs(value):,.2f}"
    return f"{symbol}{value:,.2f}"


def _render_results(
    result: dict[str, object],
    final_prices: np.ndarray,
    losses: np.ndarray,
    risk: dict[str, float],
    horizon_years: float,
    n_simulations: int,
    confidence_level: float,
    seed: int,
    currency: str,
) -> None:
    """Show portfolio metrics, distribution, and holdings."""
    names = result["names"]
    prices = result["prices"]
    quantities = result["quantities"]
    initial_value = float(result["initial_value"])
    symbol = CURRENCY_SYMBOLS[currency]
    terminal_values = calculate_portfolio_value(final_prices, quantities)
    var_value = float(risk["var"])
    cvar_value = float(risk["cvar"])

    st.subheader("Portfolio risk metrics")
    st.caption(
        f"{n_simulations:,} scenarios  ·  {horizon_years:g}-year horizon  ·  "
        f"{confidence_level:.1%} confidence  ·  seed {seed}"
    )

    first_row = st.columns(3)
    first_row[0].metric("Initial portfolio value", _money(initial_value, symbol))
    first_row[1].metric(
        f"Value at Risk ({confidence_level:.1%})",
        _money(var_value, symbol),
        help="The simulated loss threshold exceeded in the worst tail of scenarios.",
    )
    first_row[2].metric(
        f"Expected shortfall / CVaR ({confidence_level:.1%})",
        _money(cvar_value, symbol),
        help="The average loss among scenarios beyond the VaR threshold.",
    )

    second_row = st.columns(3)
    second_row[0].metric(
        "Expected loss",
        _money(float(risk["expected_loss"]), symbol),
        help="Average loss across all simulated scenarios. Negative values indicate an average gain.",
    )
    second_row[1].metric("Probability of loss", f"{float(risk['loss_probability']):.1%}")
    second_row[2].metric(
        "Loss volatility",
        _money(float(risk["loss_volatility"]), symbol),
        help="Sample standard deviation of simulated portfolio losses.",
    )

    st.subheader("Simulated loss distribution")
    figure = go.Figure()
    figure.add_trace(
        go.Histogram(
            x=losses,
            nbinsx=70,
            name="Scenario losses",
            marker_color="#7c91e8",
            opacity=0.88,
            hovertemplate="Loss: %{x:,.2f}<br>Scenarios: %{y}<extra></extra>",
        )
    )
    figure.add_vline(
        x=0,
        line_width=1,
        line_dash="dot",
        line_color="#7c8798",
        annotation_text="Break-even",
        annotation_position="bottom right",
    )
    figure.add_vline(
        x=var_value,
        line_width=2,
        line_dash="dash",
        line_color="#f09b4a",
        annotation_text=f"VaR {confidence_level:.1%}: {_money(var_value, symbol)}",
        annotation_position="top left",
        annotation_font_color="#a65c12",
    )
    figure.add_vline(
        x=cvar_value,
        line_width=2,
        line_dash="dash",
        line_color="#c64c68",
        annotation_text=f"CVaR: {_money(cvar_value, symbol)}",
        annotation_position="top right",
        annotation_font_color="#9a2945",
    )
    figure.update_layout(
        template="plotly_white",
        height=430,
        bargap=0.06,
        margin=dict(l=20, r=20, t=55, b=20),
        xaxis_title=f"Portfolio loss ({currency})",
        yaxis_title="Number of scenarios",
        showlegend=False,
        hovermode="x unified",
    )
    figure.update_xaxes(tickprefix=symbol, tickformat=",.0f", showgrid=True, gridcolor="#edf0f5")
    figure.update_yaxes(showgrid=True, gridcolor="#edf0f5")
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.caption(
        "Positive values are losses; negative values are gains. VaR marks the selected "
        "loss quantile, while CVaR averages the worst tail beyond that threshold."
    )

    holding_values = prices * quantities
    holdings = pd.DataFrame(
        {
            "Asset": names,
            "Price": [_money(float(price), symbol) for price in prices],
            "Units held": [f"{quantity:,.4f}" for quantity in quantities],
            "Current value": [_money(float(value), symbol) for value in holding_values],
            "Portfolio weight": [f"{weight:.1%}" for weight in holding_values / initial_value],
        }
    )
    with st.expander("Portfolio holdings and additional results"):
        st.dataframe(holdings, hide_index=True, width="stretch")
        details = st.columns(3)
        details[0].metric("Expected terminal value", _money(float(np.mean(terminal_values)), symbol))
        details[1].metric("Median terminal value", _money(float(np.median(terminal_values)), symbol))
        details[2].metric("Worst simulated loss", _money(float(np.max(losses)), symbol))


st.title("Market Risk Lab")
st.caption("Explore portfolio risk with correlated geometric Brownian motion and Monte Carlo scenarios.")

with st.sidebar:
    st.header("Scenario inputs")
    asset_count = st.selectbox("Number of assets", options=[2, 3, 4, 5], index=1)
    position_mode = st.radio(
        "Position sizing",
        options=["Units held", "Target weights (%)"],
        help="The engine values positions in units. Target weights are converted into units using the portfolio value below.",
    )
    currency = st.selectbox(
        "Display currency",
        options=list(CURRENCY_SYMBOLS),
        index=0,
        help="Formatting only. Choose the currency used by your input prices; no FX conversion is applied.",
    )

    with st.form("market-risk-scenario", border=False):
        position_column = "Units" if position_mode == "Units held" else "Weight (%)"
        st.markdown("#### Portfolio assumptions")
        st.caption(
            "Expected returns and volatilities are annual percentages. "
            "Short positions are not supported."
        )
        asset_table = st.data_editor(
            _default_assets(asset_count, position_mode),
            hide_index=True,
            num_rows="fixed",
            width="stretch",
            key=f"assets-{asset_count}-{position_mode}",
            column_config={
                "Asset": st.column_config.TextColumn("Asset", disabled=True),
                "Price": st.column_config.NumberColumn("Price", min_value=0.01, max_value=1e12, step=1.0, format="%.2f"),
                position_column: st.column_config.NumberColumn(
                    position_column,
                    min_value=0.0,
                    max_value=1e12,
                    step=1.0,
                    format="%.2f",
                ),
                "Expected return (%)": st.column_config.NumberColumn(
                    "Expected return (%)", min_value=-100.0, max_value=100.0, step=1.0, format="%.1f"
                ),
                "Volatility (%)": st.column_config.NumberColumn(
                    "Volatility (%)", min_value=0.0, max_value=300.0, step=1.0, format="%.1f"
                ),
            },
        )

        target_portfolio_value = None
        if position_mode == "Target weights (%)":
            target_portfolio_value = st.number_input(
                "Target portfolio value",
                min_value=1.0,
                max_value=1e12,
                value=100_000.0,
                step=10_000.0,
                format="%.2f",
                help="The target weights must sum to 100%.",
            )

        st.markdown("#### Correlation matrix")
        st.caption("Enter matching values on both sides of the diagonal. Keep each diagonal value at 1.00.")
        correlation_template = _default_correlation_table(asset_count)
        correlation_table = st.data_editor(
            correlation_template,
            hide_index=True,
            num_rows="fixed",
            width="stretch",
            key=f"correlations-{asset_count}",
            disabled=["Asset"],
            column_config={
                "Asset": st.column_config.TextColumn("Asset", disabled=True),
                **{
                    name: st.column_config.NumberColumn(
                        name,
                        min_value=-1.0,
                        max_value=1.0,
                        step=0.05,
                        format="%.2f",
                    )
                    for name in ASSET_NAMES[:asset_count]
                },
            },
        )

        st.markdown("#### Simulation settings")
        horizon_years = st.number_input(
            "Horizon (years)",
            min_value=0.01,
            max_value=30.0,
            value=1.0,
            step=0.25,
            format="%.2f",
        )
        n_simulations = st.number_input(
            "Number of simulations",
            min_value=1_000,
            max_value=500_000,
            value=100_000,
            step=1_000,
            format="%d",
        )
        confidence_level = st.number_input(
            "Confidence level",
            min_value=0.900,
            max_value=0.999,
            value=0.950,
            step=0.010,
            format="%.3f",
            help="For example, 0.950 means 95% confidence.",
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=2**32 - 1,
            value=42,
            step=1,
            format="%d",
            help="Keep the same seed to reproduce the same scenarios.",
        )
        submitted = st.form_submit_button(
            "Run simulation",
            type="primary",
            width="stretch",
        )

if not submitted:
    st.info("Set your portfolio assumptions in the sidebar, then select **Run simulation**.")
    with st.expander("Model overview"):
        st.markdown(
            """
            Each asset's terminal price is simulated with a geometric Brownian motion:

            S(T) = S(0) × exp((μ − σ²/2)T + σ√T Z)

            The standard-normal shocks Z are correlated using the entered correlation
            matrix. Portfolio loss is initial value minus simulated terminal value.
            The correlation matrix must be positive definite for the engine's Cholesky
            transformation.
            """
        )
else:
    try:
        prepared = _prepare_inputs(
            asset_table=asset_table,
            correlation_table=correlation_table,
            position_mode=position_mode,
            horizon_years=float(horizon_years),
            n_simulations=int(n_simulations),
            confidence_level=float(confidence_level),
            seed=int(seed),
            target_portfolio_value=target_portfolio_value,
        )
        final_prices = simulate_terminal_prices(
            initial_prices=prepared["prices"],
            expected_returns=prepared["expected_returns"],
            volatilities=prepared["volatilities"],
            correlation_matrix=prepared["correlations"],
            horizon_years=float(horizon_years),
            n_simulations=int(n_simulations),
            seed=int(seed),
        )
        losses = calculate_portfolio_losses(
            prepared["prices"],
            final_prices,
            prepared["quantities"],
        )
        risk = calculate_risk_metrics(losses, float(confidence_level))
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
        message = str(exc)
        if "positive definite" in message.lower():
            message = (
                "The correlation matrix must be positive definite. "
                "Adjust the correlations so no asset is an exact linear combination of the others."
            )
        st.error(f"Could not run the simulation: {message}")
    else:
        _render_results(
            result=prepared,
            final_prices=final_prices,
            losses=losses,
            risk=risk,
            horizon_years=float(horizon_years),
            n_simulations=int(n_simulations),
            confidence_level=float(confidence_level),
            seed=int(seed),
            currency=currency,
        )
