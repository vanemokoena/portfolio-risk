"""Plotly chart builders with a shared dark theme."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from risk import metrics
from risk.stress import HISTORICAL_SCENARIOS

TEAL, BLUE, AMBER, RED = "#00C2A8", "#4C9AFF", "#FFB020", "#FF5A5F"
PURPLE, GREEN = "#B388FF", "#3DDC97"
ASSET_COLORS = [BLUE, AMBER, PURPLE, GREEN, "#FF8FAB", "#7AD7F0", "#C3E88D", "#F78C6C"]
GRID = "rgba(255,255,255,0.07)"


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _style(fig, title, height=380, hover="x unified", legend=True):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(text=title, x=0.0, xanchor="left", font=dict(size=16)),
        height=height,
        margin=dict(l=10, r=10, t=60, b=10),
        hovermode=hover,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# ---- Overview ---------------------------------------------------------

def growth_chart(returns: pd.DataFrame, port: pd.Series):
    growth = (1 + returns).cumprod() * 100
    pg = (1 + port).cumprod() * 100
    fig = go.Figure()
    for i, col in enumerate(growth.columns):
        fig.add_trace(go.Scatter(x=growth.index, y=growth[col], name=col, opacity=0.65,
                                 line=dict(width=1.2, color=ASSET_COLORS[i % len(ASSET_COLORS)]),
                                 hovertemplate="%{y:.1f}"))
    fig.add_trace(go.Scatter(x=pg.index, y=pg, name="Portfolio", line=dict(width=3, color=TEAL),
                             hovertemplate="%{y:.1f}"))
    fig.update_xaxes(
        rangeslider=dict(visible=True, thickness=0.07),
        rangeselector=dict(
            bgcolor="#161B26", activecolor=TEAL, font=dict(color="white"),
            buttons=[dict(count=1, label="1Y", step="year", stepmode="backward"),
                     dict(count=5, label="5Y", step="year", stepmode="backward"),
                     dict(step="all", label="All")]))
    fig.update_yaxes(title="Growth of 100")
    return _style(fig, "Growth of 100 invested", height=480)


def drawdown_chart(port: pd.Series):
    dd = metrics.drawdown(port) * 100
    fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", name="Drawdown",
                               line=dict(color=RED, width=1.5), fillcolor=_rgba(RED, 0.25),
                               hovertemplate="%{y:.2f}%"))
    fig.update_yaxes(title="% below previous peak")
    return _style(fig, "Drawdown", legend=False)


def rolling_vol_chart(port: pd.Series, window: int = 60):
    vol = port.rolling(window).std() * np.sqrt(metrics.TRADING_DAYS) * 100
    fig = go.Figure(go.Scatter(x=vol.index, y=vol, name="Rolling volatility",
                               line=dict(color=AMBER, width=2), hovertemplate="%{y:.1f}%"))
    fig.add_hline(y=float(port.std() * np.sqrt(metrics.TRADING_DAYS) * 100),
                  line=dict(color="white", dash="dot", width=1),
                  annotation_text="Full-period average", annotation_position="top left")
    fig.update_yaxes(title="Annualised %")
    return _style(fig, f"Rolling {window}-day volatility", legend=False)


def distribution_chart(port: pd.Series, var: float, es: float, alpha: float):
    fig = go.Figure(go.Histogram(x=port * 100, nbinsx=80, opacity=0.85, name="Daily returns",
                                 marker=dict(color=BLUE, line=dict(width=0)),
                                 hovertemplate="%{x:.2f}%<br>%{y} days<extra></extra>"))
    fig.add_vline(x=-var * 100, line=dict(color=AMBER, dash="dash", width=2),
                  annotation_text=f"VaR {var:.2%}", annotation_position="top right")
    fig.add_vline(x=-es * 100, line=dict(color=RED, dash="dash", width=2),
                  annotation_text=f"ES {es:.2%}", annotation_position="top left")
    fig.update_xaxes(title="Daily return (%)")
    fig.update_yaxes(title="Number of days")
    return _style(fig, f"Return distribution and {alpha:.1%} tail risk", hover="closest", legend=False)


def var_methods_chart(var_h, var_p, var_mc, es, alpha):
    labels = ["Historical VaR", "Parametric VaR", "Monte Carlo VaR", "Expected Shortfall"]
    vals = [var_h, var_p, var_mc, es]
    fig = go.Figure(go.Bar(x=labels, y=[v * 100 for v in vals], marker_color=[TEAL, BLUE, PURPLE, RED],
                           text=[f"{v:.2%}" for v in vals], textposition="outside",
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_traces(cliponaxis=False)
    fig.update_yaxes(title="1-day loss (%)")
    return _style(fig, f"Risk measures at {alpha:.1%} confidence", hover="closest", legend=False)


def corr_heatmap(returns: pd.DataFrame):
    corr = returns.corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=list(corr.columns), y=list(corr.columns), zmin=-1, zmax=1,
        colorscale=[[0, BLUE], [0.5, "#1B2130"], [1, RED]],
        text=np.round(corr.values, 2), texttemplate="%{text}",
        hovertemplate="%{x} / %{y}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Correlation of daily returns", hover="closest", legend=False)


def contribution_chart(weights: pd.Series, risk_share: pd.Series):
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Weight", x=list(weights.index), y=weights.values * 100, marker_color=BLUE,
                         hovertemplate="%{y:.1f}%"))
    fig.add_trace(go.Bar(name="Share of risk", x=list(risk_share.index), y=risk_share.values * 100,
                         marker_color=RED, hovertemplate="%{y:.1f}%"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title="%")
    return _style(fig, "Capital weight vs share of portfolio risk")


# ---- VaR backtest -----------------------------------------------------

def backtest_chart(port: pd.Series, var: pd.Series, exc: pd.Series, alpha: float):
    df = pd.concat([port, var], axis=1).dropna()
    df.columns = ["ret", "var"]
    hits = exc[exc].index
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["ret"] * 100, name="Daily return", opacity=0.6,
                             line=dict(color=BLUE, width=1), hovertemplate="%{y:.2f}%"))
    fig.add_trace(go.Scatter(x=df.index, y=-df["var"] * 100, name=f"-VaR ({alpha:.1%})",
                             line=dict(color=AMBER, width=2), hovertemplate="%{y:.2f}%"))
    fig.add_trace(go.Scatter(x=hits, y=df.loc[hits, "ret"] * 100, name="Exception", mode="markers",
                             marker=dict(color=RED, size=7, line=dict(color="white", width=0.5)),
                             hovertemplate="%{y:.2f}%"))
    fig.update_yaxes(title="Daily return (%)")
    return _style(fig, "Daily returns vs rolling VaR forecast (red = VaR breached)", height=450)


def cumulative_exceptions_chart(exc: pd.Series, alpha: float):
    actual = exc.astype(int).cumsum()
    expected = (1 - alpha) * np.arange(1, len(exc) + 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=exc.index, y=actual, name="Actual exceptions",
                             line=dict(color=RED, width=2.5)))
    fig.add_trace(go.Scatter(x=exc.index, y=expected, name="Expected if model is correct",
                             line=dict(color="white", width=1.5, dash="dot")))
    fig.update_yaxes(title="Cumulative exceptions")
    return _style(fig, "Cumulative VaR exceptions: actual vs expected")


def exceptions_by_year_chart(exc: pd.Series, alpha: float):
    grp = exc.groupby(exc.index.year)
    counts, expected = grp.sum(), grp.size() * (1 - alpha)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=counts.index, y=counts.values, name="Actual", marker_color=RED))
    fig.add_trace(go.Scatter(x=expected.index, y=expected.values, name="Expected", mode="lines+markers",
                             line=dict(color="white", dash="dot")))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title="Exceptions")
    return _style(fig, "Exceptions by year (clusters reveal crisis periods)")


# ---- Stress tests -----------------------------------------------------

def scenario_bar_chart(table: pd.DataFrame):
    t = table[table["days"] > 0]
    vals = t["cumulative_return"] * 100
    fig = go.Figure(go.Bar(x=list(t.index), y=vals, marker_color=[GREEN if v >= 0 else RED for v in vals],
                           text=[f"{v:.1f}%" for v in vals], textposition="outside",
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_traces(cliponaxis=False)
    fig.update_yaxes(title="Cumulative return (%)")
    return _style(fig, "Portfolio return during historical crises", hover="closest", legend=False)


def scenario_paths_chart(port: pd.Series):
    fig = go.Figure()
    colors = [RED, AMBER, PURPLE]
    for i, (name, (s, e)) in enumerate(HISTORICAL_SCENARIOS.items()):
        window = port.loc[s:e]
        if window.empty:
            continue
        path = ((1 + window).cumprod() - 1) * 100
        fig.add_trace(go.Scatter(x=np.arange(1, len(path) + 1), y=path.values, name=name,
                                 line=dict(width=2.5, color=colors[i % 3]), hovertemplate="%{y:.1f}%"))
    fig.update_xaxes(title="Trading days since scenario start")
    fig.update_yaxes(title="Cumulative return (%)")
    return _style(fig, "How each crisis unfolded")


def shock_chart(weights: dict, shocks: dict):
    contrib = {t: weights[t] * shocks.get(t, 0.0) * 100 for t in weights}
    fig = go.Figure(go.Bar(x=list(contrib), y=list(contrib.values()),
                           marker_color=[GREEN if v >= 0 else RED for v in contrib.values()],
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(title="Contribution to portfolio P&L (%)")
    return _style(fig, "Where the loss comes from", hover="closest", legend=False, height=320)


# ---- Monte Carlo ------------------------------------------------------

def mc_fan_chart(paths: np.ndarray, start_value: float):
    vals = start_value * (1 + paths)
    days = np.arange(1, vals.shape[1] + 1)
    q = {p: np.percentile(vals, p, axis=0) for p in (5, 25, 50, 75, 95)}
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=days, y=q[95], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=days, y=q[5], fill="tonexty", fillcolor=_rgba(TEAL, 0.15), line=dict(width=0),
                             name="5th to 95th percentile", hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=days, y=q[75], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=days, y=q[25], fill="tonexty", fillcolor=_rgba(TEAL, 0.3), line=dict(width=0),
                             name="25th to 75th percentile", hovertemplate="%{y:,.0f}"))
    fig.add_trace(go.Scatter(x=days, y=q[50], name="Median", line=dict(color=TEAL, width=3),
                             hovertemplate="%{y:,.0f}"))
    fig.add_hline(y=start_value, line=dict(color="white", dash="dot", width=1))
    fig.update_xaxes(title="Trading days from today")
    fig.update_yaxes(title="Portfolio value")
    return _style(fig, "Simulated portfolio value (fan chart)", height=450)


def mc_terminal_chart(paths: np.ndarray, start_value: float):
    final = start_value * (1 + paths[:, -1])
    fig = go.Figure(go.Histogram(x=final, nbinsx=60, marker=dict(color=PURPLE, line=dict(width=0)),
                                 opacity=0.85, hovertemplate="%{x:,.0f}<br>%{y} simulations<extra></extra>"))
    fig.add_vline(x=start_value, line=dict(color="white", dash="dash"), annotation_text="Starting value",
                  annotation_position="top")
    fig.update_xaxes(title="Portfolio value at end of horizon")
    fig.update_yaxes(title="Simulations")
    return _style(fig, "Distribution of final outcomes", hover="closest", legend=False, height=360)
