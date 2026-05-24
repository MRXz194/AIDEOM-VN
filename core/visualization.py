"""
core/visualization.py
Plotly chart helpers dùng chung cho tất cả modules.
"""
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

COLORS = {
    "primary": "#6366f1",
    "secondary": "#a855f7",
    "accent": "#06b6d4",
    "success": "#10b981",
    "warning": "#f59e0b",
    "danger": "#ef4444",
    "bg": "#0f1117",
    "card": "#1a1f2e",
    "text": "#e2e8f0",
    "muted": "#94a3b8",
}

PALETTE = px.colors.qualitative.Bold
GRADIENT = ["#6366f1", "#8b5cf6", "#a855f7", "#c026d3", "#06b6d4"]

LAYOUT_BASE = dict(
    paper_bgcolor="rgba(15,17,23,0)",
    plot_bgcolor="rgba(26,31,46,0.6)",
    font=dict(family="Inter", color="#e2e8f0"),
    title_font=dict(size=16, color="#a5b4fc"),
    margin=dict(l=50, r=30, t=60, b=50),
    xaxis=dict(gridcolor="rgba(99,102,241,0.15)", zerolinecolor="rgba(99,102,241,0.3)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.15)", zerolinecolor="rgba(99,102,241,0.3)"),
)


def apply_layout(fig, title="", height=420):
    layout = LAYOUT_BASE.copy()
    layout["title"] = title
    layout["height"] = height
    fig.update_layout(**layout)
    return fig


def bar_chart(x, y, title="", xlabel="", ylabel="", color=None, horizontal=False):
    if horizontal:
        fig = go.Figure(go.Bar(
            x=y, y=x, orientation="h",
            marker=dict(
                color=y if color is None else color,
                colorscale=[[0, "#6366f1"], [0.5, "#a855f7"], [1, "#06b6d4"]],
                showscale=False,
            ),
        ))
        fig.update_layout(xaxis_title=ylabel, yaxis_title=xlabel)
    else:
        fig = go.Figure(go.Bar(
            x=x, y=y,
            marker=dict(
                color=y if color is None else color,
                colorscale=[[0, "#6366f1"], [0.5, "#a855f7"], [1, "#06b6d4"]],
                showscale=False,
            ),
        ))
        fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    return apply_layout(fig, title)


def line_chart(x, ys: dict, title="", xlabel="", ylabel=""):
    fig = go.Figure()
    for i, (name, y) in enumerate(ys.items()):
        fig.add_trace(go.Scatter(
            x=x, y=y, name=name, mode="lines+markers",
            line=dict(color=GRADIENT[i % len(GRADIENT)], width=2.5),
            marker=dict(size=7),
        ))
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel, legend=dict(bgcolor="rgba(0,0,0,0)"))
    return apply_layout(fig, title)


def scatter_pareto(x, y, labels=None, title="Pareto Front", xlabel="", ylabel=""):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers",
        marker=dict(size=9, color=COLORS["primary"],
                    line=dict(color=COLORS["accent"], width=1)),
        text=labels, hovertemplate="%{text}<br>" + xlabel + ": %{x:.3f}<br>" + ylabel + ": %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title=xlabel, yaxis_title=ylabel)
    return apply_layout(fig, title)


def radar_chart(categories, values_dict: dict, title="Radar"):
    fig = go.Figure()
    for i, (name, vals) in enumerate(values_dict.items()):
        fig.add_trace(go.Scatterpolar(
            r=vals + [vals[0]], theta=categories + [categories[0]],
            fill="toself", name=name,
            line=dict(color=GRADIENT[i % len(GRADIENT)]),
            fillcolor=f"rgba{tuple(int(GRADIENT[i % len(GRADIENT)].lstrip('#')[j:j+2], 16) for j in (0, 2, 4)) + (0.15,)}",
        ))
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(26,31,46,0.6)",
            radialaxis=dict(gridcolor="rgba(99,102,241,0.2)", color="#94a3b8"),
            angularaxis=dict(gridcolor="rgba(99,102,241,0.2)", color="#94a3b8"),
        ),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return apply_layout(fig, title, height=450)


def heatmap(z, x_labels, y_labels, title="", colorscale="Viridis"):
    fig = go.Figure(go.Heatmap(
        z=z, x=x_labels, y=y_labels,
        colorscale=[[0, "#0f1117"], [0.5, "#6366f1"], [1, "#06b6d4"]],
        text=[[f"{v:.3f}" for v in row] for row in z],
        texttemplate="%{text}", textfont=dict(size=11),
    ))
    return apply_layout(fig, title)


def pie_chart(labels, values, title=""):
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=GRADIENT * 3),
        hole=0.35,
        textfont=dict(size=12),
    ))
    return apply_layout(fig, title)


def histogram_chart(data, title="", xlabel="", nbins=30):
    fig = go.Figure(go.Histogram(
        x=data, nbinsx=nbins,
        marker=dict(color=COLORS["primary"], opacity=0.8,
                    line=dict(color=COLORS["accent"], width=0.5)),
    ))
    fig.update_layout(xaxis_title=xlabel, yaxis_title="Tần suất", bargap=0.05)
    return apply_layout(fig, title)
