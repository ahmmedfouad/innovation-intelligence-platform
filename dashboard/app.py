"""
Global Innovation & Funding Intelligence Platform
===================================================

Professional analytics dashboard built with Streamlit.
Provides interactive exploration of global funding opportunities,
sector intelligence, and regional insights.

Run with: streamlit run dashboard/app.py
"""

import os
import sys
import logging

import streamlit as st
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dashboard.data_pipeline import load_data
from src.visualization.charts import (
    plot_sector_funding, plot_trend_analysis, plot_top_programs,
    plot_geographic_distribution, plot_sector_radar,
    plot_funding_heatmap, plot_funding_pie,
)
from src.analytics.market_analysis.market_analyzer import (
    analyze_global_trends, identify_top_opportunities, calculate_sector_growth,
)
from src.analytics.funding_analysis.funding_analyzer import (
    analyze_sector_funding, analyze_regional_distribution,
    analyze_funding_tiers, get_funding_summary_stats,
)
from src.ai_analysis.sector_classification.classifier import detect_emerging_sectors
from src.ai_analysis.trend_detection.trend_detector import detect_funding_trends, forecast_simple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page Configuration ──────────────────────────────────────────────
st.set_page_config(
    page_title="Innovation Intelligence Platform",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Global overrides ──────────────────────────────── */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* ── Header text ───────────────────────────────────── */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #94A3B8;
        margin-bottom: 1.5rem;
    }

    /* ── KPI metric cards ─────────────────────────────── */
    div[data-testid="stMetric"] {
        background: #1E293B;
        border: 1px solid #334155;
        border-left: 4px solid #6366F1;
        padding: 16px 20px;
        border-radius: 10px;
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F1F5F9 !important;
        font-size: 1.5rem !important;
        font-weight: 700 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricDelta"] {
        color: #94A3B8 !important;
    }

    /* ── Tabs ──────────────────────────────────────────── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1E293B;
        border-radius: 10px;
        padding: 6px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 0.95rem;
        font-weight: 600;
        color: #94A3B8;
        border-radius: 8px;
        padding: 8px 20px;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #E2E8F0;
        background-color: #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4F46E5 !important;
        color: #FFFFFF !important;
    }

    /* ── Sidebar ───────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stMarkdown li {
        color: #CBD5E1;
    }

    /* ── Data tables ───────────────────────────────────── */
    .stDataFrame {
        border: 1px solid #334155;
        border-radius: 8px;
        overflow: hidden;
    }

    /* ── Markdown inside body ──────────────────────────── */
    .main .stMarkdown h3, .main .stMarkdown h4 {
        color: #E2E8F0;
        font-weight: 600;
    }
    .main .stMarkdown p {
        color: #CBD5E1;
    }

    /* ── Buttons ───────────────────────────────────────── */
    .stButton > button {
        background-color: #4F46E5;
        color: #FFFFFF;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 1.25rem;
        transition: background-color 0.2s;
    }
    .stButton > button:hover {
        background-color: #6366F1;
        color: #FFFFFF;
    }

    /* ── Download button ───────────────────────────────── */
    .stDownloadButton > button {
        background-color: #1E293B;
        color: #E2E8F0;
        border: 1px solid #334155;
        border-radius: 8px;
    }
    .stDownloadButton > button:hover {
        background-color: #334155;
        color: #FFFFFF;
    }

    /* ── Dividers ──────────────────────────────────────── */
    hr {
        border-color: #1E293B;
    }

    /* ── Info / Success / Warning boxes ────────────────── */
    div[data-testid="stAlert"] {
        background-color: #1E293B;
        color: #CBD5E1;
        border-radius: 8px;
    }

    /* ── Footer ────────────────────────────────────────── */
    .platform-footer {
        text-align: center;
        color: #64748B;
        padding: 1.5rem 0;
        font-size: 0.85rem;
        border-top: 1px solid #1E293B;
        margin-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Data Loading ────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_data():
    """Load and cache the processed dataset."""
    return load_data()


def main():
    """Main dashboard application."""

    # ── Sidebar ─────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(
            "<div style='text-align:center; padding: 1rem 0 0.5rem;'>"
            "<span style='font-size:2.4rem;'>🌐</span>"
            "<h2 style='margin:0.25rem 0 0; color:#E2E8F0; font-size:1.15rem; font-weight:700;'>Innovation Intelligence</h2>"
            "<p style='color:#64748B; font-size:0.78rem; margin:0;'>Funding & Sector Analytics</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        # Load data
        with st.spinner("Loading data..."):
            df = get_data()

        st.markdown(
            f"<div style='background:#1E293B; border:1px solid #334155; border-radius:8px; "
            f"padding:10px 14px; margin-bottom:1rem; text-align:center;'>"
            f"<span style='color:#34D399; font-weight:600;'>✓</span> "
            f"<span style='color:#CBD5E1; font-size:0.9rem;'>{len(df)} programs loaded</span></div>",
            unsafe_allow_html=True,
        )

        st.markdown("### Filters")

        # Sector filter
        sectors = ["All"] + sorted(df["sector"].unique().tolist()) if "sector" in df.columns else ["All"]
        selected_sector = st.selectbox("Sector", sectors)

        # Country filter
        countries = ["All"] + sorted(df["country"].unique().tolist()) if "country" in df.columns else ["All"]
        selected_country = st.selectbox("Country", countries)

        # Funding range
        if "funding_amount" in df.columns:
            min_val = int(df["funding_amount"].min())
            max_val = int(df["funding_amount"].max())
            funding_range = st.slider(
                "Funding Range (USD)",
                min_value=min_val,
                max_value=max_val,
                value=(min_val, max_val),
                format="$%d",
            )
        else:
            funding_range = (0, 1_000_000_000)

        # Year filter
        if "deadline_year" in df.columns:
            years = sorted(df["deadline_year"].dropna().unique().astype(int).tolist())
            if years:
                selected_years = st.multiselect("Deadline Year", years, default=years)
            else:
                selected_years = []
        else:
            selected_years = []

        st.markdown("---")
        st.markdown("### 📊 Quick Stats")

        stats = get_funding_summary_stats(df)
        st.metric("Total Programs", f"{stats.get('total_programs', 0):,}")
        st.metric("Total Funding", f"${stats.get('total_funding_usd', 0):,.0f}")
        st.metric("Sectors", stats.get("unique_sectors", 0))
        st.metric("Countries", stats.get("unique_countries", 0))

        if st.button("🔄 Refresh Data"):
            st.cache_data.clear()
            st.rerun()

    # ── Apply Filters ───────────────────────────────────────────────
    filtered_df = df.copy()

    if selected_sector != "All":
        filtered_df = filtered_df[filtered_df["sector"] == selected_sector]
    if selected_country != "All":
        filtered_df = filtered_df[filtered_df["country"] == selected_country]
    if "funding_amount" in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df["funding_amount"] >= funding_range[0]) &
            (filtered_df["funding_amount"] <= funding_range[1])
        ]
    if selected_years and "deadline_year" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["deadline_year"].isin(selected_years)]

    # ── Header ──────────────────────────────────────────────────────
    col_title, col_badge = st.columns([5, 1])
    with col_title:
        st.markdown('<div class="main-header">Global Innovation & Funding Intelligence Platform</div>', unsafe_allow_html=True)
        st.markdown('<div class="sub-header">Real-time analytics for funding opportunities, sector trends, and strategic insights</div>', unsafe_allow_html=True)
    with col_badge:
        st.markdown(
            "<div style='text-align:right; padding-top:0.8rem;'>"
            "<span style='background:#1E293B; border:1px solid #334155; padding:6px 14px; "
            "border-radius:20px; color:#818CF8; font-size:0.8rem; font-weight:600;'>v1.0</span>"
            "</div>",
            unsafe_allow_html=True,
        )

    # ── Navigation Tabs ─────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Executive Intelligence",
        "🔍 Funding Explorer",
        "🧠 Sector Intelligence",
        "🌍 Regional Insights",
    ])

    # ────────────────────────────────────────────────────────────────
    # TAB 1: Executive Intelligence
    # ────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("### Executive Dashboard")
        st.markdown("High-level overview of global funding landscape")

        # KPI Row
        col1, col2, col3, col4, col5 = st.columns(5)

        filtered_stats = get_funding_summary_stats(filtered_df)

        with col1:
            st.metric(
                "Total Programs",
                f"{filtered_stats.get('total_programs', 0):,}",
                delta=f"{filtered_stats.get('total_programs', 0) - stats.get('total_programs', 0):+,}" if selected_sector != "All" or selected_country != "All" else None,
            )
        with col2:
            st.metric(
                "Total Funding",
                f"${filtered_stats.get('total_funding_usd', 0):,.0f}",
            )
        with col3:
            st.metric(
                "Avg Funding",
                f"${filtered_stats.get('avg_funding_usd', 0):,.0f}",
            )
        with col4:
            st.metric(
                "Top Sector",
                filtered_stats.get("top_sector", "N/A"),
            )
        with col5:
            st.metric(
                "Top Country",
                filtered_stats.get("top_country", "N/A"),
            )

        st.markdown("---")

        # Charts row 1
        col_left, col_right = st.columns(2)

        with col_left:
            st.plotly_chart(plot_sector_funding(filtered_df), use_container_width=True)

        with col_right:
            st.plotly_chart(plot_trend_analysis(filtered_df), use_container_width=True)

        # Charts row 2
        col_left2, col_right2 = st.columns(2)

        with col_left2:
            st.plotly_chart(plot_funding_pie(filtered_df, "sector"), use_container_width=True)

        with col_right2:
            st.plotly_chart(plot_top_programs(filtered_df, top_n=10), use_container_width=True)

    # ────────────────────────────────────────────────────────────────
    # TAB 2: Funding Explorer
    # ────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### Funding Opportunities Explorer")
        st.markdown("Browse and search through all funding programs")

        # Search bar
        search_query = st.text_input("🔍 Search programs", placeholder="Enter keywords to search...")

        search_df = filtered_df.copy()
        if search_query:
            mask = (
                search_df["program_name"].str.contains(search_query, case=False, na=False) |
                search_df["description"].str.contains(search_query, case=False, na=False) if "description" in search_df.columns
                else search_df["program_name"].str.contains(search_query, case=False, na=False)
            )
            search_df = search_df[mask]

        st.info(f"Showing {len(search_df)} programs")

        # Display columns
        display_cols = [
            col for col in [
                "program_name", "sector", "country", "funding_amount",
                "funding_tier", "deadline", "source", "eligibility",
            ] if col in search_df.columns
        ]

        if not search_df.empty:
            # Format for display
            display_df = search_df[display_cols].copy()
            if "funding_amount" in display_df.columns:
                display_df["funding_amount"] = display_df["funding_amount"].apply(
                    lambda x: f"${x:,.0f}" if pd.notna(x) else "N/A"
                )
            if "deadline" in display_df.columns:
                display_df["deadline"] = pd.to_datetime(display_df["deadline"], errors="coerce").dt.strftime("%Y-%m-%d")

            st.dataframe(
                display_df,
                width="stretch",
                height=500,
                column_config={
                    "program_name": st.column_config.TextColumn("Program Name", width="large"),
                    "funding_amount": st.column_config.TextColumn("Funding Amount"),
                    "sector": st.column_config.TextColumn("Sector"),
                    "country": st.column_config.TextColumn("Country"),
                    "deadline": st.column_config.TextColumn("Deadline"),
                },
            )

            # Download button
            csv = search_df[display_cols].to_csv(index=False)
            st.download_button(
                "📥 Download Results as CSV",
                csv,
                "funding_programs.csv",
                "text/csv",
            )
        else:
            st.warning("No programs match your filters.")

        # Tier distribution
        st.markdown("---")
        st.markdown("### Funding Tier Distribution")
        tier_analysis = analyze_funding_tiers(filtered_df)
        if not tier_analysis.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(tier_analysis, use_container_width=True)
            with col2:
                st.plotly_chart(
                    plot_funding_pie(filtered_df, "funding_tier", top_n=5),
                    use_container_width=True,
                )

    # ────────────────────────────────────────────────────────────────
    # TAB 3: Sector Intelligence
    # ────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("### AI-Powered Sector Intelligence")
        st.markdown("Sector classification, growth analysis, and emerging trends")

        # Sector analysis
        sector_analysis = analyze_sector_funding(filtered_df)

        if not sector_analysis.empty:
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Sector Funding Summary")
                display_sector = sector_analysis.copy()
                for col in ["total_funding", "avg_funding", "median_funding", "max_funding", "min_funding", "std_funding"]:
                    if col in display_sector.columns:
                        display_sector[col] = display_sector[col].apply(lambda x: f"${x:,.0f}")
                st.dataframe(display_sector, use_container_width=True, height=400)

            with col2:
                st.plotly_chart(plot_sector_radar(filtered_df), use_container_width=True)

        # Growth analysis
        st.markdown("---")
        st.markdown("#### Sector Growth Analysis")

        growth = calculate_sector_growth(filtered_df)
        if not growth.empty:
            col1, col2 = st.columns(2)

            with col1:
                display_growth = growth.copy()
                display_growth["total_funding"] = display_growth["total_funding"].apply(lambda x: f"${x:,.0f}")
                display_growth["cagr"] = display_growth["cagr"].apply(lambda x: f"{x:.1%}")
                display_growth["avg_funding_growth"] = display_growth["avg_funding_growth"].apply(lambda x: f"{x:.1%}")
                st.dataframe(display_growth, use_container_width=True)

            with col2:
                st.plotly_chart(plot_funding_heatmap(filtered_df), use_container_width=True)

        # Emerging sectors
        st.markdown("---")
        st.markdown("#### 🚀 Emerging Sectors")

        emerging = detect_emerging_sectors(filtered_df)
        if not emerging.empty:
            emerging_only = emerging[emerging["is_emerging"] == True]
            if not emerging_only.empty:
                for _, row in emerging_only.iterrows():
                    with st.container():
                        cols = st.columns([2, 1, 1, 1])
                        cols[0].markdown(f"**{row['sector']}**")
                        cols[1].metric("Program Growth", f"{row['avg_program_growth']:.0%}")
                        cols[2].metric("Funding Growth", f"{row['avg_funding_growth']:.0%}")
                        cols[3].metric("Total Funding", f"${row['total_funding']:,.0f}")
            else:
                st.info("No emerging sectors detected with current filters.")

        # Trend detection
        st.markdown("---")
        st.markdown("#### 📈 Funding Trends")

        trends = detect_funding_trends(filtered_df)
        if not trends.empty:
            st.dataframe(
                trends.style.map(
                    lambda v: "color: green" if v == "Increasing" else "color: red" if v == "Decreasing" else "",
                    subset=["trend_direction"],
                ),
                use_container_width=True,
            )

    # ────────────────────────────────────────────────────────────────
    # TAB 4: Regional Insights
    # ────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("### Regional Funding Insights")
        st.markdown("Geographic distribution of funding opportunities")

        # Geographic visualization
        st.plotly_chart(plot_geographic_distribution(filtered_df), use_container_width=True)

        st.markdown("---")

        # Regional breakdown
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Funding by Region")
            if "region" in filtered_df.columns:
                region_data = filtered_df.groupby("region").agg(
                    program_count=("program_name", "count"),
                    total_funding=("funding_amount", "sum"),
                    avg_funding=("funding_amount", "mean"),
                ).reset_index().sort_values("total_funding", ascending=False)

                display_region = region_data.copy()
                for col in ["total_funding", "avg_funding"]:
                    display_region[col] = display_region[col].apply(lambda x: f"${x:,.0f}")
                st.dataframe(display_region, use_container_width=True)

                st.plotly_chart(
                    plot_funding_pie(filtered_df, "region"),
                    use_container_width=True,
                )

        with col2:
            st.markdown("#### Top Countries by Funding")
            regional_analysis = analyze_regional_distribution(filtered_df)
            if not regional_analysis.empty:
                top_countries = regional_analysis.head(15).copy()
                for col in ["total_funding", "avg_funding"]:
                    if col in top_countries.columns:
                        top_countries[col] = top_countries[col].apply(lambda x: f"${x:,.0f}")
                st.dataframe(top_countries, use_container_width=True)

                st.plotly_chart(
                    plot_funding_pie(filtered_df, "country", top_n=10),
                    use_container_width=True,
                )

        # Forecast
        st.markdown("---")
        st.markdown("#### 🔮 Funding Forecast")

        forecast = forecast_simple(filtered_df, years_ahead=3)
        if not forecast.empty:
            import plotly.graph_objects as go

            fig = go.Figure()

            historical = forecast[forecast["is_forecast"] == False]
            predicted = forecast[forecast["is_forecast"] == True]

            fig.add_trace(go.Scatter(
                x=historical["deadline_year"],
                y=historical["total_funding"],
                mode="lines+markers",
                name="Historical",
                line=dict(color="#818CF8", width=3),
                marker=dict(size=8),
            ))

            if not predicted.empty:
                # Connect historical to forecast
                connect_x = [historical["deadline_year"].iloc[-1]] + predicted["deadline_year"].tolist()
                connect_y = [historical["total_funding"].iloc[-1]] + predicted["total_funding"].tolist()

                fig.add_trace(go.Scatter(
                    x=connect_x,
                    y=connect_y,
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(color="#34D399", width=3, dash="dash"),
                    marker=dict(size=8),
                ))

            fig.update_layout(
                title="Funding Forecast (Linear Projection)",
                xaxis_title="Year",
                yaxis_title="Total Funding (USD)",
                height=400,
                font=dict(family="Segoe UI, Arial, sans-serif", color="#E2E8F0"),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#334155", zerolinecolor="#475569"),
                yaxis=dict(gridcolor="#334155", zerolinecolor="#475569"),
                legend=dict(font=dict(color="#CBD5E1")),
            )

            st.plotly_chart(fig, use_container_width=True)

    # ── Footer ──────────────────────────────────────────────────────
    st.markdown(
        f"<div class='platform-footer'>"
        f"Global Innovation & Funding Intelligence Platform &nbsp;·&nbsp; "
        f"Powered by Python, Streamlit & AI &nbsp;·&nbsp; "
        f"{len(df)} programs across {df['sector'].nunique() if 'sector' in df.columns else 0} sectors"
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
