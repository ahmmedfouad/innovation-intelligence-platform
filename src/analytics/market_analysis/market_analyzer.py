"""
Market Analysis Module.

Provides strategic market intelligence for business development teams.
"""

import logging

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def analyze_global_trends(df: pd.DataFrame) -> dict:
    """
    Analyze global funding trends and generate strategic insights.

    Args:
        df: Transformed funding DataFrame.

    Returns:
        Dictionary containing trend analysis results.
    """
    if df.empty:
        return {}

    insights = {
        "total_programs": len(df),
        "total_funding": df["funding_amount"].sum(),
        "avg_funding": df["funding_amount"].mean(),
        "median_funding": df["funding_amount"].median(),
        "unique_sectors": df["sector"].nunique() if "sector" in df.columns else 0,
        "unique_countries": df["country"].nunique() if "country" in df.columns else 0,
    }

    # Top sectors by funding
    if "sector" in df.columns:
        sector_funding = df.groupby("sector")["funding_amount"].sum().sort_values(ascending=False)
        insights["top_sectors"] = sector_funding.head(10).to_dict()

    # Top countries by funding
    if "country" in df.columns:
        country_funding = df.groupby("country")["funding_amount"].sum().sort_values(ascending=False)
        insights["top_countries"] = country_funding.head(10).to_dict()

    # Yearly trends
    if "deadline_year" in df.columns:
        yearly = df.groupby("deadline_year")["funding_amount"].sum().sort_index()
        insights["yearly_funding"] = yearly.to_dict()

    logger.info("Global trend analysis complete")
    return insights


def identify_top_opportunities(
    df: pd.DataFrame,
    min_amount: float = 0,
    sectors: list[str] = None,
    top_n: int = 20,
) -> pd.DataFrame:
    """
    Identify top funding opportunities based on amount and relevance.

    Args:
        df: Funding DataFrame.
        min_amount: Minimum funding amount filter.
        sectors: List of sectors to filter (optional).
        top_n: Number of top opportunities to return.

    Returns:
        DataFrame of top funding opportunities.
    """
    if df.empty:
        return df

    filtered = df[df["funding_amount"] >= min_amount]

    if sectors:
        filtered = filtered[filtered["sector"].isin(sectors)]

    # Score opportunities
    if "funding_amount" in filtered.columns and len(filtered) > 0:
        max_amount = filtered["funding_amount"].max()
        if max_amount > 0:
            filtered = filtered.copy()
            filtered["opportunity_score"] = filtered["funding_amount"] / max_amount * 100
        else:
            filtered = filtered.copy()
            filtered["opportunity_score"] = 0

    # Sort by funding amount
    result = filtered.sort_values("funding_amount", ascending=False).head(top_n)

    logger.info(f"Identified {len(result)} top opportunities")
    return result


def calculate_sector_growth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate sector-level growth metrics.

    Args:
        df: Funding DataFrame with year data.

    Returns:
        DataFrame with sector growth analysis.
    """
    if df.empty or "sector" not in df.columns or "deadline_year" not in df.columns:
        return pd.DataFrame()

    growth_data = []
    for sector in df["sector"].unique():
        sector_df = df[df["sector"] == sector]
        yearly = sector_df.groupby("deadline_year").agg(
            program_count=("program_name", "count"),
            total_funding=("funding_amount", "sum"),
        ).reset_index().sort_values("deadline_year")

        if len(yearly) >= 2:
            count_growth = yearly["program_count"].pct_change().mean()
            funding_growth = yearly["total_funding"].pct_change().mean()

            # Compound annual growth rate (CAGR)
            if yearly["total_funding"].iloc[0] > 0 and len(yearly) > 1:
                n_years = yearly["deadline_year"].iloc[-1] - yearly["deadline_year"].iloc[0]
                if n_years > 0:
                    cagr = (yearly["total_funding"].iloc[-1] / yearly["total_funding"].iloc[0]) ** (1 / n_years) - 1
                else:
                    cagr = 0
            else:
                cagr = 0
        else:
            count_growth = 0
            funding_growth = 0
            cagr = 0

        growth_data.append({
            "sector": sector,
            "total_programs": len(sector_df),
            "total_funding": sector_df["funding_amount"].sum(),
            "avg_program_growth": count_growth,
            "avg_funding_growth": funding_growth,
            "cagr": cagr,
            "latest_year_programs": yearly["program_count"].iloc[-1] if not yearly.empty else 0,
        })

    result = pd.DataFrame(growth_data)
    if not result.empty:
        result = result.sort_values("cagr", ascending=False)

    return result
