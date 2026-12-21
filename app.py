"""Streamlit dashboard. Run with:  streamlit run app.py"""
import pandas as pd
import plotly.express as px
import streamlit as st

from risk import backtest, metrics, stress
from risk.data import load_prices, to_returns

st.set_page_config(page_title="Portfolio Risk Dashboard", layout="wide")
st.title("Portfolio Risk Dashboard")

with st.sidebar:
    tickers_raw = st.text_input("Tickers (comma separated)", "SPY, TLT, GLD, QQQ")
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    weights = [st.number_input(f"Weight {t}", 0.0, 1.0, round(1 / len(tickers), 2), 0.05) for t in tickers]
    start = st.date_input("Start date", pd.Timestamp("2007-01-01"))
    alpha = st.select_slider("Confidence level", [0.90, 0.95, 0.975, 0.99], value=0.95)
    window = st.slider("Backtest window (days)", 100, 500, 250, 25)

if sum(weights) == 0:
    st.stop()


@st.cache_data(show_spinner="Downloading prices...")
def get_returns(tickers, start):
    return to_returns(load_prices(list(tickers), start=str(start)))


returns = get_returns(tuple(tickers), start)
port = metrics.portfolio_returns(returns, weights)

tab1, tab2, tab3 = st.tabs(["Overview", "VaR Backtest", "Stress Tests"])

with tab1:
    cols = st.columns(3)
    for i, (k, v) in enumerate(metrics.summary(port, alpha).items()):
        cols[i % 3].metric(k, f"{v:.2f}" if k == "Sharpe ratio" else f"{v:.2%}")
    st.plotly_chart(px.line(metrics.drawdown(port), title="Drawdown"), use_container_width=True)
    st.plotly_chart(px.imshow(returns.corr(), text_auto=".2f", title="Correlation"), use_container_width=True)
    mc = metrics.var_monte_carlo(returns, weights, alpha)
    st.write(f"Monte Carlo VaR ({alpha:.1%}): **{mc:.2%}**")

with tab2:
    bt = backtest.backtest(port, window, alpha)
    k = bt["kupiec"]
    st.write(f"Exceptions: **{k['exceptions']}** vs expected **{k['expected']:.0f}** "
             f"(p-value {k['p_value']:.3f}) -> "
             f"{'model REJECTED' if k['reject_model'] else 'model not rejected'}")
    plot_df = pd.DataFrame({"Return": port, "-VaR": -bt["var"]}).dropna()
    st.plotly_chart(px.line(plot_df, title="Returns vs VaR forecast"), use_container_width=True)

with tab3:
    st.dataframe(stress.run_historical_scenarios(port).style.format("{:.2%}", subset=["cumulative_return", "worst_day"]))
