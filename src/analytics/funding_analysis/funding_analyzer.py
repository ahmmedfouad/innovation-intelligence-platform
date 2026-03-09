"""
Funding Analysis Module.

Detailed analysis of funding distributions, patterns,
and competitive landscape.
"""

import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def analyze_sector_funding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze funding distribution by sector.

    Args:
        df: Funding DataFrame.

    Returns:
        Sector funding analysis DataFrame.
    """
    if df.empty or "sector" not in df.columns:
        return pd.DataFrame()

    analysis = df.groupby("sector").agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        median_funding=("funding_amount", "median"),
        max_funding=("funding_amount", "max"),
        min_funding=("funding_amount", "min"),
        std_funding=("funding_amount", "std"),
    ).reset_index()

    # Calculate market share
    total = analysis["total_funding"].sum()
    if total > 0:
        analysis["market_share_pct"] = (analysis["total_funding"] / total * 100).round(2)
    else:
        analysis["market_share_pct"] = 0

    # Sort by total funding
    analysis = analysis.sort_values("total_funding", ascending=False)

    return analysis


def analyze_regional_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze funding distribution by region and country.

    Args:
        df: Funding DataFrame.

    Returns:
        Regional funding analysis DataFrame.
    """
    if df.empty or "country" not in df.columns:
        return pd.DataFrame()

    group_cols = ["country"]
    if "region" in df.columns:
        group_cols = ["region", "country"]

    analysis = df.groupby(group_cols).agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        sector_count=("sector", "nunique") if "sector" in df.columns else ("program_name", "count"),
    ).reset_index()

    analysis = analysis.sort_values("total_funding", ascending=False)
    return analysis


def analyze_funding_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze the distribution of funding tiers.

    Args:
        df: Funding DataFrame.

    Returns:
        Tier distribution analysis DataFrame.
    """
    if df.empty or "funding_tier" not in df.columns:
        return pd.DataFrame()

    analysis = df.groupby("funding_tier").agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
    ).reset_index()

    total_programs = analysis["program_count"].sum()
    if total_programs > 0:
        analysis["pct_of_programs"] = (analysis["program_count"] / total_programs * 100).round(2)

    return analysis


def analyze_source_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """
    Analyze data sources and their contribution.

    Args:
        df: Funding DataFrame.

    Returns:
        Source analysis DataFrame.
    """
    if df.empty or "source" not in df.columns:
        return pd.DataFrame()

    analysis = df.groupby("source").agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        sector_count=("sector", "nunique") if "sector" in df.columns else ("program_name", "count"),
        country_count=("country", "nunique") if "country" in df.columns else ("program_name", "count"),
    ).reset_index()

    analysis = analysis.sort_values("program_count", ascending=False)
    return analysis


def get_funding_summary_stats(df: pd.DataFrame) -> dict:
    """
    Calculate comprehensive summary statistics.

    Args:
        df: Funding DataFrame.

    Returns:
        Dictionary with summary statistics.
    """
    if df.empty:
        return {}

    stats = {
        "total_programs": len(df),
        "total_funding_usd": df["funding_amount"].sum(),
        "avg_funding_usd": df["funding_amount"].mean(),
        "median_funding_usd": df["funding_amount"].median(),
        "max_funding_usd": df["funding_amount"].max(),
        "min_funding_usd": df["funding_amount"][df["funding_amount"] > 0].min() if (df["funding_amount"] > 0).any() else 0,
        "unique_sectors": df["sector"].nunique() if "sector" in df.columns else 0,
        "unique_countries": df["country"].nunique() if "country" in df.columns else 0,
        "unique_sources": df["source"].nunique() if "source" in df.columns else 0,
        "active_programs": df["is_active"].sum() if "is_active" in df.columns else 0,
        "top_sector": df.groupby("sector")["funding_amount"].sum().idxmax() if "sector" in df.columns and len(df) > 0 else "N/A",
        "top_country": df.groupby("country")["funding_amount"].sum().idxmax() if "country" in df.columns and len(df) > 0 else "N/A",
    }

    return stats
