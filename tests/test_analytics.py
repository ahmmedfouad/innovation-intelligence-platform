"""
Tests for the analytics modules.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.analytics.market_analysis.market_analyzer import (
    analyze_global_trends, identify_top_opportunities, calculate_sector_growth,
)
from src.analytics.funding_analysis.funding_analyzer import (
    analyze_sector_funding, analyze_regional_distribution,
    get_funding_summary_stats,
)


@pytest.fixture
def sample_funding_data():
    """Create sample funding data for testing."""
    return pd.DataFrame({
        "program_name": [f"Program {i}" for i in range(20)],
        "funding_amount": np.random.lognormal(12, 1, 20),
        "sector": np.random.choice(
            ["AI", "HealthTech", "FinTech", "Renewable Energy"], 20
        ),
        "country": np.random.choice(
            ["United States", "Germany", "Japan", "Brazil"], 20
        ),
        "region": np.random.choice(
            ["North America", "Europe", "Asia Pacific", "Latin America"], 20
        ),
        "deadline_year": np.random.choice([2025, 2026, 2027], 20),
        "is_active": [True] * 15 + [False] * 5,
        "source": ["TestSource"] * 20,
        "funding_tier": np.random.choice(
            ["Micro (<$100K)", "Small ($100K-$1M)", "Medium ($1M-$10M)"], 20
        ),
    })


class TestGlobalTrends:
    """Tests for global trend analysis."""

    def test_returns_dict(self, sample_funding_data):
        result = analyze_global_trends(sample_funding_data)
        assert isinstance(result, dict)

    def test_contains_totals(self, sample_funding_data):
        result = analyze_global_trends(sample_funding_data)
        assert "total_programs" in result
        assert "total_funding" in result
        assert result["total_programs"] == 20

    def test_contains_top_sectors(self, sample_funding_data):
        result = analyze_global_trends(sample_funding_data)
        assert "top_sectors" in result
        assert len(result["top_sectors"]) > 0

    def test_empty_input(self):
        result = analyze_global_trends(pd.DataFrame())
        assert result == {}


class TestTopOpportunities:
    """Tests for top opportunity identification."""

    def test_returns_top_n(self, sample_funding_data):
        result = identify_top_opportunities(sample_funding_data, top_n=5)
        assert len(result) <= 5

    def test_filter_by_amount(self, sample_funding_data):
        median = sample_funding_data["funding_amount"].median()
        result = identify_top_opportunities(sample_funding_data, min_amount=median)
        assert (result["funding_amount"] >= median).all()

    def test_adds_opportunity_score(self, sample_funding_data):
        result = identify_top_opportunities(sample_funding_data)
        assert "opportunity_score" in result.columns


class TestSectorFunding:
    """Tests for sector funding analysis."""

    def test_returns_dataframe(self, sample_funding_data):
        result = analyze_sector_funding(sample_funding_data)
        assert isinstance(result, pd.DataFrame)

    def test_has_market_share(self, sample_funding_data):
        result = analyze_sector_funding(sample_funding_data)
        assert "market_share_pct" in result.columns
        assert abs(result["market_share_pct"].sum() - 100) < 0.1

    def test_sorted_by_funding(self, sample_funding_data):
        result = analyze_sector_funding(sample_funding_data)
        assert result["total_funding"].is_monotonic_decreasing


class TestSectorGrowth:
    """Tests for sector growth calculation."""

    def test_computes_cagr(self, sample_funding_data):
        result = calculate_sector_growth(sample_funding_data)
        assert "cagr" in result.columns

    def test_has_all_sectors(self, sample_funding_data):
        result = calculate_sector_growth(sample_funding_data)
        assert len(result) == sample_funding_data["sector"].nunique()


class TestSummaryStats:
    """Tests for summary statistics."""

    def test_returns_dict(self, sample_funding_data):
        result = get_funding_summary_stats(sample_funding_data)
        assert isinstance(result, dict)

    def test_contains_key_metrics(self, sample_funding_data):
        result = get_funding_summary_stats(sample_funding_data)
        assert "total_programs" in result
        assert "total_funding_usd" in result
        assert "unique_sectors" in result
        assert "unique_countries" in result
        assert "top_sector" in result
