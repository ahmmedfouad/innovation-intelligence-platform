"""
Trend Detection Module.

Analyzes temporal patterns in funding data to identify
investment trends, momentum shifts, and forecasts.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def detect_funding_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect overall funding trends across the dataset.

    Args:
        df: DataFrame with funding data.

    Returns:
        DataFrame with trend analysis per sector.
    """
    if df.empty or "deadline_year" not in df.columns:
        return pd.DataFrame()

    analysis = df.dropna(subset=["deadline_year", "funding_amount"])

    trends = []
    for sector in analysis["sector"].unique() if "sector" in analysis.columns else ["All"]:
        if sector != "All":
            sector_data = analysis[analysis["sector"] == sector]
        else:
            sector_data = analysis

        yearly = sector_data.groupby("deadline_year").agg(
            count=("program_name", "count"),
            total_funding=("funding_amount", "sum"),
            avg_funding=("funding_amount", "mean"),
        ).reset_index()

        if len(yearly) >= 2:
            # Simple linear regression for trend
            x = yearly["deadline_year"].values
            y = yearly["total_funding"].values

            if len(x) > 1 and np.std(x) > 0:
                slope = np.polyfit(x, y, 1)[0]
                trend_direction = "Increasing" if slope > 0 else "Decreasing"
            else:
                slope = 0
                trend_direction = "Stable"

            trends.append({
                "sector": sector,
                "years_covered": len(yearly),
                "total_programs": yearly["count"].sum(),
                "total_funding": yearly["total_funding"].sum(),
                "trend_slope": slope,
                "trend_direction": trend_direction,
                "latest_year_funding": yearly.iloc[-1]["total_funding"],
                "latest_year_count": yearly.iloc[-1]["count"],
            })

    result = pd.DataFrame(trends)
    if not result.empty:
        result = result.sort_values("trend_slope", ascending=False)

    return result


def calculate_momentum(df: pd.DataFrame, window: int = 2) -> pd.DataFrame:
    """
    Calculate funding momentum indicators.

    Momentum measures the rate of change in funding over a rolling window.

    Args:
        df: DataFrame with yearly funding data.
        window: Number of years for rolling calculation.

    Returns:
        DataFrame with momentum indicators.
    """
    if df.empty or "deadline_year" not in df.columns:
        return pd.DataFrame()

    yearly = df.groupby("deadline_year").agg(
        total_funding=("funding_amount", "sum"),
        program_count=("program_name", "count"),
    ).reset_index().sort_values("deadline_year")

    if len(yearly) < window + 1:
        return yearly

    yearly["funding_momentum"] = yearly["total_funding"].pct_change(periods=window)
    yearly["count_momentum"] = yearly["program_count"].pct_change(periods=window)
    yearly["funding_acceleration"] = yearly["funding_momentum"].diff()

    return yearly


def forecast_simple(df: pd.DataFrame, years_ahead: int = 2) -> pd.DataFrame:
    """
    Simple linear forecast of funding trends.

    Args:
        df: DataFrame with historical funding data.
        years_ahead: Number of years to forecast.

    Returns:
        DataFrame with historical + forecasted values.
    """
    if df.empty or "deadline_year" not in df.columns:
        return pd.DataFrame()

    yearly = df.groupby("deadline_year").agg(
        total_funding=("funding_amount", "sum"),
        program_count=("program_name", "count"),
    ).reset_index().sort_values("deadline_year")

    if len(yearly) < 2:
        return yearly

    x = yearly["deadline_year"].values
    y_funding = yearly["total_funding"].values

    # Linear regression
    coeffs = np.polyfit(x, y_funding, 1)

    # Create forecast
    max_year = int(x.max())
    forecast_years = np.arange(max_year + 1, max_year + 1 + years_ahead)
    forecast_funding = np.polyval(coeffs, forecast_years)
    forecast_funding = np.maximum(forecast_funding, 0)  # Floor at 0

    forecast_df = pd.DataFrame({
        "deadline_year": forecast_years,
        "total_funding": forecast_funding,
        "program_count": 0,
        "is_forecast": True,
    })

    yearly["is_forecast"] = False
    combined = pd.concat([yearly, forecast_df], ignore_index=True)

    return combined
