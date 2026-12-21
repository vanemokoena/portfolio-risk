"""Core risk metrics. All VaR/ES values are returned as positive loss fractions."""
import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def portfolio_returns(returns: pd.DataFrame, weights) -> pd.Series:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return pd.Series(returns.values @ w, index=returns.index, name="portfolio")


def annual_vol(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TRADING_DAYS))


def sharpe(r: pd.Series, rf: float = 0.0) -> float:
    excess = r - rf / TRADING_DAYS
    return float(excess.mean() / excess.std() * np.sqrt(TRADING_DAYS))


def drawdown(r: pd.Series) -> pd.Series:
    wealth = (1 + r).cumprod()
    return wealth / wealth.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def beta(r: pd.Series, market: pd.Series) -> float:
    df = pd.concat([r, market], axis=1).dropna()
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


# ---- Value at Risk ----------------------------------------------------

def var_historical(r: pd.Series, alpha: float = 0.95) -> float:
    return float(-np.percentile(r, (1 - alpha) * 100))


def var_parametric(r: pd.Series, alpha: float = 0.95) -> float:
    """Variance-covariance VaR assuming normal returns."""
    return float(-(r.mean() + stats.norm.ppf(1 - alpha) * r.std()))


def var_monte_carlo(returns: pd.DataFrame, weights, alpha: float = 0.95,
                    n_sims: int = 100_000, seed: int = 42) -> float:
    """Simulate correlated asset returns (multivariate normal) and take the quantile."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    sims = rng.multivariate_normal(returns.mean().values, returns.cov().values, size=n_sims)
    return float(-np.percentile(sims @ w, (1 - alpha) * 100))


def expected_shortfall(r: pd.Series, alpha: float = 0.95) -> float:
    """Average loss on days worse than the historical VaR (CVaR)."""
    cutoff = -var_historical(r, alpha)
    return float(-r[r <= cutoff].mean())


def summary(r: pd.Series, alpha: float = 0.95) -> dict:
    return {
        "Annual volatility": annual_vol(r),
        "Sharpe ratio": sharpe(r),
        "Max drawdown": max_drawdown(r),
        f"Historical VaR {alpha:.0%}": var_historical(r, alpha),
        f"Parametric VaR {alpha:.0%}": var_parametric(r, alpha),
        f"Expected Shortfall {alpha:.0%}": expected_shortfall(r, alpha),
    }
