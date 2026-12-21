"""Extra analytics: risk contributions and Monte Carlo path simulation."""
import numpy as np
import pandas as pd

from risk.metrics import TRADING_DAYS


def risk_contributions(returns: pd.DataFrame, weights):
    """Return (weights, share of total portfolio variance) per asset, both summing to 1."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    cov = returns.cov().values * TRADING_DAYS
    port_var = float(w @ cov @ w)
    share = w * (cov @ w) / port_var
    return (pd.Series(w, index=returns.columns, name="weight"),
            pd.Series(share, index=returns.columns, name="risk_share"))


def simulate_paths(returns: pd.DataFrame, weights, horizon: int = 252,
                   n_sims: int = 2000, seed: int = 42) -> np.ndarray:
    """Simulate cumulative portfolio returns, shape (n_sims, horizon).
    Daily asset returns ~ multivariate normal with the sample mean and covariance."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(returns.mean().values, returns.cov().values, size=(n_sims, horizon))
    return np.cumprod(1 + draws @ w, axis=1) - 1
