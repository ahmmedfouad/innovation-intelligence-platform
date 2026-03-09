"""
Data Cleaning Module.

Provides functions for cleaning, deduplicating, and validating
scraped and imported funding program data.
"""

import logging
import re
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Master cleaning function that applies all cleaning steps.

    Args:
        df: Raw DataFrame to clean.

    Returns:
        Cleaned DataFrame.
    """
    if df.empty:
        logger.warning("Empty DataFrame passed to clean_dataset")
        return df

    logger.info(f"Starting cleaning: {len(df)} rows, {len(df.columns)} columns")

    # Drop rows with missing program names first (before string conversion)
    if "program_name" in df.columns:
        df = df.dropna(subset=["program_name"])

    df = _remove_duplicates(df)
    df = _clean_string_columns(df)

    # Drop again after string cleaning (catches "None"/"" strings)
    if "program_name" in df.columns:
        df = df.dropna(subset=["program_name"])

    df = normalize_sectors(df)
    df = _normalize_countries(df)
    df = standardize_currency(df)
    df = extract_dates(df)
    df = _validate_numeric_values(df)
    df = df.reset_index(drop=True)

    logger.info(f"Cleaning complete: {len(df)} rows remaining")
    return df


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate records based on program name and source."""
    before = len(df)

    # Remove exact duplicates
    df = df.drop_duplicates()

    # Remove near-duplicates based on program name (case-insensitive)
    if "program_name" in df.columns:
        df["_name_lower"] = df["program_name"].str.lower().str.strip()
        df = df.drop_duplicates(subset=["_name_lower", "source"] if "source" in df.columns else ["_name_lower"], keep="first")
        df = df.drop(columns=["_name_lower"])

    after = len(df)
    logger.info(f"Removed {before - after} duplicate rows")
    return df


def _clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize string columns."""
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({"nan": None, "None": None, "": None})
    return df


# Standard sector names and their aliases for normalization
SECTOR_MAPPING = {
    "Artificial Intelligence": [
        "ai", "artificial intelligence", "machine learning", "ml", "deep learning",
        "neural network", "nlp", "natural language processing", "computer vision",
    ],
    "Renewable Energy": [
        "renewable energy", "solar", "wind energy", "clean energy",
        "green energy", "sustainable energy", "energy transition",
    ],
    "HealthTech": [
        "healthtech", "health tech", "health technology", "digital health",
        "medtech", "medical technology", "telemedicine", "e-health",
    ],
    "AgriTech": [
        "agritech", "agri-tech", "agriculture technology", "smart farming",
        "precision agriculture", "agtech", "food technology", "foodtech",
    ],
    "FinTech": [
        "fintech", "financial technology", "digital payments", "insurtech",
        "regtech", "wealthtech", "neobank", "digital banking",
    ],
    "Cybersecurity": [
        "cybersecurity", "cyber security", "information security", "infosec",
        "network security", "data protection", "threat detection",
    ],
    "Biotechnology": [
        "biotechnology", "biotech", "genomics", "gene therapy",
        "bioinformatics", "synthetic biology", "life sciences",
    ],
    "CleanTech": [
        "cleantech", "clean technology", "environmental technology",
        "sustainability", "circular economy", "waste management", "water treatment",
    ],
    "EdTech": [
        "edtech", "education technology", "e-learning", "online education",
        "learning platform", "educational software",
    ],
    "SpaceTech": [
        "spacetech", "space technology", "aerospace", "satellite",
        "space exploration", "launch technology",
    ],
    "Quantum Computing": [
        "quantum computing", "quantum technology", "quantum", "qubits",
    ],
    "Robotics": [
        "robotics", "robots", "automation", "autonomous systems", "drones",
    ],
    "IoT": [
        "iot", "internet of things", "connected devices", "smart devices",
        "embedded systems", "sensor technology",
    ],
    "Blockchain": [
        "blockchain", "distributed ledger", "cryptocurrency", "web3",
        "decentralized", "smart contracts", "defi",
    ],
    "Advanced Manufacturing": [
        "advanced manufacturing", "3d printing", "additive manufacturing",
        "industry 4.0", "smart manufacturing", "industrial automation",
    ],
}


def normalize_sectors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize sector names to a standard taxonomy.

    Args:
        df: DataFrame with 'sector' column.

    Returns:
        DataFrame with normalized sector names.
    """
    if "sector" not in df.columns:
        return df

    def _map_sector(sector_text: str) -> str:
        if not sector_text or sector_text == "None":
            return "Other"

        sector_lower = sector_text.lower().strip()

        # Check direct matches first
        for standard_name, aliases in SECTOR_MAPPING.items():
            if sector_lower == standard_name.lower():
                return standard_name
            for alias in aliases:
                if alias in sector_lower:
                    return standard_name

        return sector_text.title()

    df["sector"] = df["sector"].apply(_map_sector)
    logger.info(f"Normalized sectors: {df['sector'].nunique()} unique sectors")
    return df


# Country name normalization mapping
COUNTRY_MAPPING = {
    "USA": "United States",
    "US": "United States",
    "U.S.": "United States",
    "U.S.A.": "United States",
    "United States of America": "United States",
    "UK": "United Kingdom",
    "U.K.": "United Kingdom",
    "Great Britain": "United Kingdom",
    "England": "United Kingdom",
    "Deutschland": "Germany",
    "Bundesrepublik Deutschland": "Germany",
    "Peoples Republic of China": "China",
    "PRC": "China",
    "Republic of Korea": "South Korea",
    "ROK": "South Korea",
    "Nippon": "Japan",
    "Brasil": "Brazil",
    "Bharat": "India",
    "Republic of India": "India",
    "UAE": "United Arab Emirates",
    "RSA": "South Africa",
}


def _normalize_countries(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize country names."""
    if "country" not in df.columns:
        return df

    def _map_country(name: str) -> str:
        if not name or name == "None":
            return "Unknown"
        name = name.strip()
        return COUNTRY_MAPPING.get(name, name)

    df["country"] = df["country"].apply(_map_country)
    return df


def standardize_currency(df: pd.DataFrame, target_currency: str = "USD") -> pd.DataFrame:
    """
    Standardize funding amounts to a target currency.

    Args:
        df: DataFrame with 'funding_amount' column.
        target_currency: Target currency code (default: USD).

    Returns:
        DataFrame with standardized funding amounts.
    """
    if "funding_amount" not in df.columns:
        return df

    # Convert to numeric, coercing errors
    df["funding_amount"] = pd.to_numeric(df["funding_amount"], errors="coerce")

    # Fill NaN with 0
    df["funding_amount"] = df["funding_amount"].fillna(0)

    # Clamp unrealistic values
    df.loc[df["funding_amount"] < 0, "funding_amount"] = 0
    df.loc[df["funding_amount"] > 10_000_000_000, "funding_amount"] = 0  # >$10B is likely an error

    df["currency"] = target_currency
    return df


def extract_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract and parse date fields from the DataFrame.

    Creates additional year/month columns for analysis.

    Args:
        df: DataFrame with 'deadline' column.

    Returns:
        DataFrame with parsed date columns.
    """
    if "deadline" not in df.columns:
        return df

    df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")
    df["deadline_year"] = df["deadline"].dt.year
    df["deadline_month"] = df["deadline"].dt.month

    return df


def _validate_numeric_values(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and fix numeric columns."""
    numeric_cols = ["funding_amount"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    return df
