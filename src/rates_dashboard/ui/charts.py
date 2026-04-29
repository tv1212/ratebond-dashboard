from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


def line_chart(frame: pd.DataFrame, x: str, y: str | list[str], title: str, y_title: str = "") -> go.Figure:
    fig = px.line(frame, x=x, y=y, title=title)
    fig.update_layout(height=420, yaxis_title=y_title, hovermode="x unified", margin=dict(l=20, r=20, t=55, b=20))
    return fig


def latest_curve_chart(curve_daily: pd.DataFrame, title: str = "最新收益率曲线") -> go.Figure:
    latest_date = curve_daily["date"].max()
    latest = curve_daily[curve_daily["date"] == latest_date]
    fig = px.line(latest, x="tenor", y="yield", color="curve_type", markers=True, title=f"{title} ({latest_date})")
    fig.update_layout(height=420, yaxis_title="收益率 %", xaxis_title="期限", margin=dict(l=20, r=20, t=55, b=20))
    return fig


def bar_chart(frame: pd.DataFrame, x: str, y: str, color: str | None, title: str) -> go.Figure:
    fig = px.bar(frame, x=x, y=y, color=color, title=title)
    fig.update_layout(height=380, margin=dict(l=20, r=20, t=55, b=20))
    return fig

