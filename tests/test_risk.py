import numpy as np
import pandas as pd
from risk import backtest, metrics, stress


def fake_returns(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0004, 0.01, (n, 3)), index=idx, columns=["A", "B", "C"])


def test_var_methods_agree_on_normal_data():
    r = metrics.portfolio_returns(fake_returns(20000), [1, 1, 1])
    assert abs(metrics.var_historical(r) - metrics.var_parametric(r)) < 0.001


def test_es_exceeds_var():
    r = metrics.portfolio_returns(fake_returns(), [1, 1, 1])
    assert metrics.expected_shortfall(r) > metrics.var_historical(r)


def test_kupiec_accepts_correct_model():
    r = metrics.portfolio_returns(fake_returns(5000), [1, 1, 1])
    assert not backtest.backtest(r)["kupiec"]["reject_model"]


def test_kupiec_rejects_bad_model():
    assert backtest.kupiec_pof(60, 500, 0.95)["reject_model"]


def test_custom_shock():
    assert abs(stress.custom_shock({"A": 0.5, "B": 0.5}, {"A": -0.2}) + 0.1) < 1e-9
