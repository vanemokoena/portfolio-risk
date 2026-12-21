"""Stress testing: historical scenario replay and custom shocks."""
import pandas as pd

HISTORICAL_SCENARIOS = {
    "2008 Financial Crisis": ("2008-09-02", "2008-11-20"),
    "COVID Crash": ("2020-02-19", "2020-03-23"),
    "2022 Rate Hikes": ("2022-01-03", "2022-10-12"),
}


def replay_scenario(port_returns: pd.Series, start: str, end: str) -> dict:
    """Cumulative return and worst day for the portfolio over a historical window."""
    window = port_returns.loc[start:end]
    if window.empty:
        return {"cumulative_return": float("nan"), "worst_day": float("nan"), "days": 0}
    return {
        "cumulative_return": float((1 + window).prod() - 1),
        "worst_day": float(window.min()),
        "days": len(window),
    }


def run_historical_scenarios(port_returns: pd.Series) -> pd.DataFrame:
    rows = {name: replay_scenario(port_returns, s, e) for name, (s, e) in HISTORICAL_SCENARIOS.items()}
    return pd.DataFrame(rows).T


def custom_shock(weights: dict, shocks: dict) -> float:
    """Instant portfolio P&L for asset-level shocks, e.g. {'SPY': -0.20, 'TLT': 0.05}.
    Assets with no shock are assumed unchanged."""
    total = sum(weights.values())
    return sum(w / total * shocks.get(t, 0.0) for t, w in weights.items())
