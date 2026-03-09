"""
Tests for the data cleaning module.
"""

import pytest
import pandas as pd
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.processing.data_cleaning.cleaner import (
    clean_dataset, normalize_sectors, standardize_currency, extract_dates,
)


@pytest.fixture
def sample_raw_data():
    """Create sample raw data for testing."""
    return pd.DataFrame({
        "program_name": [
            "AI Innovation Grant",
            "AI Innovation Grant",  # duplicate
            "  Renewable Energy Fund  ",
            "HealthTech Accelerator",
            None,  # should be removed
            "FinTech Challenge",
        ],
        "funding_amount": [1_000_000, 1_000_000, 500_000, 250_000, 100_000, "invalid"],
        "sector": ["ai", "ai", "Renewable Energy", "health tech", "", "fintech"],
        "country": ["USA", "USA", "UK", "Germany", "France", "Japan"],
        "deadline": ["2026-06-15", "2026-06-15", "2026-12-01", "2027-03-20", "2025-01-01", "2026-09-30"],
        "source": ["TestSource"] * 6,
        "description": ["Description"] * 6,
    })


class TestCleanDataset:
    """Tests for the master cleaning function."""

    def test_removes_null_program_names(self, sample_raw_data):
        result = clean_dataset(sample_raw_data)
        assert result["program_name"].isna().sum() == 0

    def test_removes_duplicates(self, sample_raw_data):
        result = clean_dataset(sample_raw_data)
        assert len(result) < len(sample_raw_data)

    def test_strips_whitespace(self, sample_raw_data):
        result = clean_dataset(sample_raw_data)
        for name in result["program_name"]:
            if name:
                assert name == name.strip()

    def test_handles_empty_dataframe(self):
        empty_df = pd.DataFrame()
        result = clean_dataset(empty_df)
        assert result.empty

    def test_output_has_expected_columns(self, sample_raw_data):
        result = clean_dataset(sample_raw_data)
        assert "program_name" in result.columns
        assert "funding_amount" in result.columns


class TestNormalizeSectors:
    """Tests for sector normalization."""

    def test_maps_ai_aliases(self):
        df = pd.DataFrame({"sector": ["ai", "machine learning", "deep learning"]})
        result = normalize_sectors(df)
        for val in result["sector"]:
            assert val == "Artificial Intelligence"

    def test_maps_fintech_aliases(self):
        df = pd.DataFrame({"sector": ["fintech", "financial technology"]})
        result = normalize_sectors(df)
        for val in result["sector"]:
            assert val == "FinTech"

    def test_handles_empty_sector(self):
        df = pd.DataFrame({"sector": ["", None]})
        result = normalize_sectors(df)
        assert all(result["sector"] == "Other")

    def test_preserves_unknown_sectors(self):
        df = pd.DataFrame({"sector": ["Underwater Basket Weaving"]})
        result = normalize_sectors(df)
        assert result["sector"].iloc[0] == "Underwater Basket Weaving"


class TestStandardizeCurrency:
    """Tests for currency standardization."""

    def test_converts_to_numeric(self):
        df = pd.DataFrame({"funding_amount": ["1000000", "500000"]})
        result = standardize_currency(df)
        assert result["funding_amount"].dtype in [np.float64, np.int64]

    def test_handles_invalid_values(self):
        df = pd.DataFrame({"funding_amount": ["invalid", "NaN", None]})
        result = standardize_currency(df)
        assert result["funding_amount"].isna().sum() == 0

    def test_clamps_negative_values(self):
        df = pd.DataFrame({"funding_amount": [-1000, 5000]})
        result = standardize_currency(df)
        assert (result["funding_amount"] >= 0).all()

    def test_adds_currency_column(self):
        df = pd.DataFrame({"funding_amount": [1000]})
        result = standardize_currency(df)
        assert "currency" in result.columns
        assert result["currency"].iloc[0] == "USD"


class TestExtractDates:
    """Tests for date extraction."""

    def test_parses_valid_dates(self):
        df = pd.DataFrame({"deadline": ["2026-06-15", "2027-01-01"]})
        result = extract_dates(df)
        assert "deadline_year" in result.columns
        assert "deadline_month" in result.columns
        assert result["deadline_year"].iloc[0] == 2026

    def test_handles_invalid_dates(self):
        df = pd.DataFrame({"deadline": ["not-a-date", "2026-13-40"]})
        result = extract_dates(df)
        assert result["deadline_year"].isna().all()
