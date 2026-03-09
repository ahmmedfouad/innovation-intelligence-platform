"""
Data Visualization Module.

Creates interactive Plotly charts for funding data analysis.
"""

import logging
from typing import Optional

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# Professional color palette – high-contrast for dark backgrounds
COLORS = [
    "#818CF8", "#34D399", "#F472B6", "#FBBF24", "#60A5FA",
    "#A78BFA", "#FB923C", "#2DD4BF", "#F87171", "#38BDF8",
    "#C084FC", "#4ADE80", "#FB7185", "#FACC15", "#22D3EE",
]
BRAND_COLORS = {
    "primary": "#818CF8",
    "secondary": "#FBBF24",
    "success": "#34D399",
    "danger": "#F87171",
    "warning": "#FB923C",
    "info": "#60A5FA",
    "dark": "#1E293B",
    "light": "#E2E8F0",
}

# Layout defaults – transparent so they inherit the Streamlit dark theme
LAYOUT_DEFAULTS = dict(
    font=dict(family="Segoe UI, Arial, sans-serif", size=12, color="#CBD5E1"),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=60, r=40, t=60, b=60),
    hovermode="closest",
    xaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    yaxis=dict(gridcolor="#334155", zerolinecolor="#334155"),
    legend=dict(font=dict(color="#CBD5E1")),
    title_font=dict(color="#E2E8F0", size=16),
)


def _apply_layout(fig: go.Figure, **overrides) -> None:
    """Apply LAYOUT_DEFAULTS then merge per-chart overrides (avoids duplicate-kwarg errors)."""
    fig.update_layout(**LAYOUT_DEFAULTS)
    if overrides:
        fig.update_layout(**overrides)


def plot_sector_funding(df: pd.DataFrame) -> go.Figure:
    """
    Create an interactive bar chart of funding distribution by sector.

    Args:
        df: DataFrame with 'sector' and 'funding_amount' columns.

    Returns:
        Plotly Figure object.
    """
    if df.empty or "sector" not in df.columns:
        return _empty_figure("No sector data available")

    sector_data = df.groupby("sector").agg(
        total_funding=("funding_amount", "sum"),
        program_count=("program_name", "count"),
    ).reset_index().sort_values("total_funding", ascending=True)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=sector_data["total_funding"],
        y=sector_data["sector"],
        orientation="h",
        marker_color=COLORS[:len(sector_data)],
        text=[f"${v:,.0f}" for v in sector_data["total_funding"]],
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Total Funding: $%{x:,.0f}<br>"
            "<extra></extra>"
        ),
    ))

    _apply_layout(
        fig,
        title="Funding Distribution by Sector",
        xaxis_title="Total Funding (USD)",
        yaxis_title="",
        height=max(400, len(sector_data) * 35),
    )

    return fig


def plot_trend_analysis(df: pd.DataFrame) -> go.Figure:
    """
    Create a line chart showing yearly funding trends.

    Args:
        df: DataFrame with 'deadline_year' and 'funding_amount' columns.

    Returns:
        Plotly Figure object.
    """
    if df.empty or "deadline_year" not in df.columns:
        return _empty_figure("No trend data available")

    yearly = df.groupby("deadline_year").agg(
        total_funding=("funding_amount", "sum"),
        program_count=("program_name", "count"),
    ).reset_index().sort_values("deadline_year")

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Scatter(
            x=yearly["deadline_year"],
            y=yearly["total_funding"],
            mode="lines+markers",
            name="Total Funding",
            line=dict(color=BRAND_COLORS["primary"], width=3),
            marker=dict(size=8),
            hovertemplate="Year: %{x}<br>Funding: $%{y:,.0f}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Bar(
            x=yearly["deadline_year"],
            y=yearly["program_count"],
            name="Program Count",
            marker_color=BRAND_COLORS["secondary"],
            opacity=0.5,
            hovertemplate="Year: %{x}<br>Programs: %{y}<extra></extra>",
        ),
        secondary_y=True,
    )

    _apply_layout(
        fig,
        title="Yearly Funding Trends",
        height=450,
        legend=dict(x=0.01, y=0.99),
    )
    fig.update_xaxes(title_text="Year", dtick=1)
    fig.update_yaxes(title_text="Total Funding (USD)", secondary_y=False)
    fig.update_yaxes(title_text="Number of Programs", secondary_y=True)

    return fig


def plot_top_programs(df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """
    Create a bar chart of top funding programs.

    Args:
        df: DataFrame with funding program data.
        top_n: Number of top programs to display.

    Returns:
        Plotly Figure object.
    """
    if df.empty:
        return _empty_figure("No program data available")

    top = df.nlargest(top_n, "funding_amount")[["program_name", "funding_amount", "sector", "country"]]
    top = top.sort_values("funding_amount", ascending=True)

    # Truncate long names
    top["display_name"] = top["program_name"].str[:50]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=top["funding_amount"],
        y=top["display_name"],
        orientation="h",
        marker_color=BRAND_COLORS["primary"],
        text=[f"${v:,.0f}" for v in top["funding_amount"]],
        textposition="outside",
        textfont=dict(color="#E2E8F0"),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Funding: $%{x:,.0f}<br>"
            "<extra></extra>"
        ),
    ))

    _apply_layout(
        fig,
        title=f"Top {top_n} Funding Programs",
        xaxis_title="Funding Amount (USD)",
        yaxis_title="",
        height=max(400, top_n * 30),
    )

    return fig


def plot_geographic_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Create a treemap showing geographic funding distribution.

    Args:
        df: DataFrame with 'country', 'region', and 'funding_amount'.

    Returns:
        Plotly Figure object.
    """
    if df.empty or "country" not in df.columns:
        return _empty_figure("No geographic data available")

    country_data = df.groupby(
        ["region", "country"] if "region" in df.columns else ["country"]
    ).agg(
        total_funding=("funding_amount", "sum"),
        program_count=("program_name", "count"),
    ).reset_index()

    if "region" in country_data.columns:
        fig = px.treemap(
            country_data,
            path=["region", "country"],
            values="total_funding",
            color="total_funding",
            color_continuous_scale="Viridis",
            title="Global Funding Distribution",
            hover_data={"program_count": True},
        )
    else:
        fig = px.treemap(
            country_data,
            path=["country"],
            values="total_funding",
            color="total_funding",
            color_continuous_scale="Viridis",
            title="Funding Distribution by Country",
        )

    _apply_layout(fig, height=500)

    return fig


def plot_sector_radar(df: pd.DataFrame) -> go.Figure:
    """
    Create a radar chart showing multi-dimensional sector comparison.

    Args:
        df: DataFrame with sector data.

    Returns:
        Plotly Figure object.
    """
    if df.empty or "sector" not in df.columns:
        return _empty_figure("No sector data available")

    sector_stats = df.groupby("sector").agg(
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        program_count=("program_name", "count"),
        country_count=("country", "nunique") if "country" in df.columns else ("program_name", "count"),
    ).reset_index()

    # Normalize values 0-1 for radar
    top_sectors = sector_stats.nlargest(8, "total_funding")

    for col in ["total_funding", "avg_funding", "program_count", "country_count"]:
        max_val = top_sectors[col].max()
        if max_val > 0:
            top_sectors[col + "_norm"] = top_sectors[col] / max_val
        else:
            top_sectors[col + "_norm"] = 0

    categories = ["Total Funding", "Avg Funding", "Program Count", "Country Reach"]

    fig = go.Figure()

    for _, row in top_sectors.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row["total_funding_norm"], row["avg_funding_norm"],
               row["program_count_norm"], row["country_count_norm"]],
            theta=categories,
            fill="toself",
            name=row["sector"],
            opacity=0.6,
        ))

    _apply_layout(
        fig,
        title="Sector Comparison Radar",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], gridcolor="#334155", linecolor="#475569"),
            angularaxis=dict(gridcolor="#334155", linecolor="#475569"),
            bgcolor="rgba(0,0,0,0)",
        ),
        height=500,
    )

    return fig


def plot_funding_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Create a heatmap of funding by sector and region.

    Args:
        df: DataFrame with sector, region, and funding data.

    Returns:
        Plotly Figure object.
    """
    if df.empty or "sector" not in df.columns or "region" not in df.columns:
        return _empty_figure("Need sector and region data for heatmap")

    pivot = df.pivot_table(
        values="funding_amount",
        index="sector",
        columns="region",
        aggfunc="sum",
        fill_value=0,
    )

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="Viridis",
        hovertemplate="Sector: %{y}<br>Region: %{x}<br>Funding: $%{z:,.0f}<extra></extra>",
    ))

    _apply_layout(
        fig,
        title="Funding Heatmap: Sector vs Region",
        xaxis_title="Region",
        yaxis_title="Sector",
        height=max(400, len(pivot) * 30),
    )

    return fig


def plot_funding_pie(df: pd.DataFrame, column: str = "sector", top_n: int = 10) -> go.Figure:
    """
    Create a pie chart of funding distribution.

    Args:
        df: Funding DataFrame.
        column: Column to group by.
        top_n: Number of top categories to show.

    Returns:
        Plotly Figure object.
    """
    if df.empty or column not in df.columns:
        return _empty_figure(f"No {column} data available")

    group_data = df.groupby(column)["funding_amount"].sum().sort_values(ascending=False)

    # Combine smaller categories into "Other"
    if len(group_data) > top_n:
        top = group_data.head(top_n)
        other = pd.Series({"Other": group_data.tail(len(group_data) - top_n).sum()})
        group_data = pd.concat([top, other])

    fig = go.Figure(data=[go.Pie(
        labels=group_data.index,
        values=group_data.values,
        hole=0.4,
        textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>Funding: $%{value:,.0f}<br>Share: %{percent}<extra></extra>",
    )])

    _apply_layout(
        fig,
        title=f"Funding Distribution by {column.title()}",
        height=450,
    )

    return fig


def _empty_figure(message: str) -> go.Figure:
    """Create a figure with a message when no data is available."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        font=dict(size=16, color="#94A3B8"),
        showarrow=False,
    )
    _apply_layout(
        fig,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=300,
    )
    return fig
