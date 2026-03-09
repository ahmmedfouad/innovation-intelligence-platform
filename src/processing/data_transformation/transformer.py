"""
Data Transformation Module.

Transforms cleaned data into analysis-ready formats,
applies feature engineering, and produces aggregated datasets.
"""

import logging
import os

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")


def transform_funding_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all transformations to produce analysis-ready data.

    Args:
        df: Cleaned DataFrame.

    Returns:
        Transformed DataFrame with additional features.
    """
    if df.empty:
        return df

    df = _add_funding_tiers(df)
    df = _add_region_classification(df)
    df = _add_program_age(df)

    logger.info(f"Transformation complete: {len(df)} rows, {len(df.columns)} columns")
    return df


def _add_funding_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """Classify programs into funding tiers."""
    if "funding_amount" not in df.columns:
        return df

    conditions = [
        df["funding_amount"] < 100_000,
        (df["funding_amount"] >= 100_000) & (df["funding_amount"] < 1_000_000),
        (df["funding_amount"] >= 1_000_000) & (df["funding_amount"] < 10_000_000),
        df["funding_amount"] >= 10_000_000,
    ]
    choices = ["Micro (<$100K)", "Small ($100K-$1M)", "Medium ($1M-$10M)", "Large (>$10M)"]
    df["funding_tier"] = np.select(conditions, choices, default="Unknown")
    return df


# Region mapping
REGION_MAP = {
    "United States": "North America",
    "Canada": "North America",
    "Mexico": "North America",
    "United Kingdom": "Europe",
    "Germany": "Europe",
    "France": "Europe",
    "Netherlands": "Europe",
    "Sweden": "Europe",
    "Switzerland": "Europe",
    "Norway": "Europe",
    "Denmark": "Europe",
    "Finland": "Europe",
    "Spain": "Europe",
    "Italy": "Europe",
    "Belgium": "Europe",
    "Austria": "Europe",
    "Ireland": "Europe",
    "Poland": "Europe",
    "Portugal": "Europe",
    "Japan": "Asia Pacific",
    "South Korea": "Asia Pacific",
    "Singapore": "Asia Pacific",
    "Australia": "Asia Pacific",
    "New Zealand": "Asia Pacific",
    "China": "Asia Pacific",
    "India": "Asia Pacific",
    "Taiwan": "Asia Pacific",
    "Thailand": "Asia Pacific",
    "Vietnam": "Asia Pacific",
    "Indonesia": "Asia Pacific",
    "Malaysia": "Asia Pacific",
    "Palestine": "Middle East",
    "United Arab Emirates": "Middle East",
    "Saudi Arabia": "Middle East",
    "Qatar": "Middle East",
    "Brazil": "Latin America",
    "Argentina": "Latin America",
    "Chile": "Latin America",
    "Colombia": "Latin America",
    "Kenya": "Africa",
    "Nigeria": "Africa",
    "South Africa": "Africa",
    "Ghana": "Africa",
    "Rwanda": "Africa",
    "Egypt": "Africa",
}


def _add_region_classification(df: pd.DataFrame) -> pd.DataFrame:
    """Add geographic region based on country."""
    if "country" not in df.columns:
        return df

    df["region"] = df["country"].map(REGION_MAP).fillna("Other")
    return df


def _add_program_age(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate days until deadline from today."""
    if "deadline" not in df.columns:
        return df

    df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")
    today = pd.Timestamp.now()
    df["days_until_deadline"] = (df["deadline"] - today).dt.days
    df["is_active"] = df["days_until_deadline"] > 0
    return df


def create_sector_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create aggregated sector summary.

    Args:
        df: Transformed DataFrame.

    Returns:
        Sector-level summary DataFrame.
    """
    if df.empty or "sector" not in df.columns:
        return pd.DataFrame()

    summary = df.groupby("sector").agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        median_funding=("funding_amount", "median"),
        max_funding=("funding_amount", "max"),
        country_count=("country", "nunique"),
    ).reset_index()

    summary = summary.sort_values("total_funding", ascending=False)
    return summary


def create_country_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce country-level aggregation.

    Args:
        df: Transformed DataFrame.

    Returns:
        Country-level summary DataFrame.
    """
    if df.empty or "country" not in df.columns:
        return pd.DataFrame()

    summary = df.groupby(["country", "region"] if "region" in df.columns else ["country"]).agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        sector_count=("sector", "nunique") if "sector" in df.columns else ("program_name", "count"),
    ).reset_index()

    summary = summary.sort_values("total_funding", ascending=False)
    return summary


def create_yearly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Produce year-level aggregation.

    Args:
        df: Transformed DataFrame.

    Returns:
        Year-level summary DataFrame.
    """
    if df.empty or "deadline_year" not in df.columns:
        return pd.DataFrame()

    summary = df.groupby("deadline_year").agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
        avg_funding=("funding_amount", "mean"),
        sector_count=("sector", "nunique") if "sector" in df.columns else ("program_name", "count"),
    ).reset_index()

    summary = summary.sort_values("deadline_year")
    return summary


def save_processed_data(df: pd.DataFrame, filename: str) -> str:
    """Save processed data to the processed data directory."""
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved processed data to {filepath}")
    return filepath
