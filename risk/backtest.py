"""VaR backtesting: rolling forecasts, exception counts, Kupiec POF test."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import xlogy


def rolling_var(r: pd.Series, window: int = 250, alpha: float = 0.95) -> pd.Series:
    """One-day-ahead historical VaR. shift(1) ensures no look-ahead bias."""
    return -r.rolling(window).quantile(1 - alpha).shift(1)


def exceptions(r: pd.Series, var: pd.Series) -> pd.Series:
    """True on days the realised loss exceeded the VaR forecast."""
    df = pd.concat([r, var], axis=1).dropna()
    return df.iloc[:, 0] < -df.iloc[:, 1]


def kupiec_pof(n_exceptions: int, n_obs: int, alpha: float = 0.95) -> dict:
    """Kupiec proportion-of-failures test. H0: exception rate == 1 - alpha."""
    p = 1 - alpha
    x, n = n_exceptions, n_obs
    phat = x / n
    ll_null = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll_alt = xlogy(n - x, 1 - phat) + xlogy(x, phat)
    lr = -2 * (ll_null - ll_alt)
    p_value = 1 - stats.chi2.cdf(lr, df=1)
    return {
        "exceptions": x,
        "observations": n,
        "expected": p * n,
        "exception_rate": phat,
        "LR": float(lr),
        "p_value": float(p_value),
        "reject_model": bool(p_value < 0.05),
    }


def backtest(r: pd.Series, window: int = 250, alpha: float = 0.95) -> dict:
    var = rolling_var(r, window, alpha)
    exc = exceptions(r, var)
    return {"var": var, "exceptions": exc, "kupiec": kupiec_pof(int(exc.sum()), len(exc), alpha)}
