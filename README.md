# Portfolio Risk Dashboard

A Python toolkit and Streamlit app for measuring, backtesting and stress-testing portfolio market risk.

## Features
- **Risk metrics:** volatility, Sharpe, max drawdown, beta
- **Value at Risk:** historical, parametric (variance-covariance) and Monte Carlo
- **Expected Shortfall (CVaR)**
- **VaR backtesting:** rolling one-day-ahead forecasts with the Kupiec proportion-of-failures test
- **Stress testing:** replay of 2008, COVID and 2022 plus custom shocks

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app.py
```

## Project structure
```
risk/data.py       price download + returns
risk/metrics.py    risk metrics, VaR, ES
risk/backtest.py   rolling VaR, exceptions, Kupiec test
risk/stress.py     scenario replay and custom shocks
app.py             Streamlit dashboard
tests/             unit tests
```

## Results
_Add screenshots and a short findings section here (e.g. "Historical VaR at 95% failed the Kupiec test during 2020 because...")._

## Assumptions and limitations
- Returns are assumed i.i.d. for parametric and Monte Carlo VaR; real returns have fat tails and volatility clustering.
- Weights are held constant (no rebalancing costs).
- Historical scenarios need assets that existed during the window.

## Roadmap
- [ ] GARCH volatility forecasting
- [ ] Christoffersen independence test
- [ ] Multi-day VaR and Student-t Monte Carlo
