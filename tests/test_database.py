"""
Tests for the database layer.
"""

import pytest
import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database.models.schema import Base, FundingProgram, Sector, Country
from src.database.repositories.funding_repository import (
    get_engine, initialize_database, create_tables,
    insert_records, query_funding_data, get_database_stats,
)


@pytest.fixture
def test_engine(tmp_path):
    """Create a test database engine with in-memory SQLite."""
    db_path = tmp_path / "test.db"
    engine = get_engine(f"sqlite:///{db_path}")
    create_tables(engine)
    return engine


@pytest.fixture
def sample_data():
    """Create sample data for insertion."""
    return pd.DataFrame({
        "program_name": ["AI Grant", "Energy Fund", "HealthTech Award"],
        "funding_amount": [1_000_000, 2_000_000, 500_000],
        "sector": ["Artificial Intelligence", "Renewable Energy", "HealthTech"],
        "country": ["United States", "Germany", "Japan"],
        "region": ["North America", "Europe", "Asia Pacific"],
        "description": ["AI research funding", "Green energy investment", "Health innovation"],
        "eligibility": ["Startups", "Companies", "Research Institutions"],
        "deadline": ["2026-06-15", "2026-12-01", "2027-03-20"],
        "deadline_year": [2026, 2026, 2027],
        "is_active": [True, True, True],
        "source": ["TestSource", "TestSource", "TestSource"],
        "currency": ["USD", "USD", "USD"],
        "funding_tier": ["Medium ($1M-$10M)", "Medium ($1M-$10M)", "Small ($100K-$1M)"],
    })


class TestDatabaseInitialization:
    """Tests for database setup."""

    def test_create_engine(self, tmp_path):
        db_path = tmp_path / "test.db"
        engine = get_engine(f"sqlite:///{db_path}")
        assert engine is not None

    def test_create_tables(self, test_engine):
        # Tables should exist after creation
        from sqlalchemy import inspect
        inspector = inspect(test_engine)
        tables = inspector.get_table_names()
        assert "funding_programs" in tables
        assert "sectors" in tables
        assert "countries" in tables
        assert "organizations" in tables
        assert "investments" in tables
        assert "applications" in tables


class TestInsertRecords:
    """Tests for data insertion."""

    def test_insert_records(self, test_engine, sample_data):
        count = insert_records(test_engine, sample_data)
        assert count == 3

    def test_inserts_create_sectors(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        from sqlalchemy.orm import sessionmaker
        Session = sessionmaker(bind=test_engine)
        session = Session()
        sectors = session.query(Sector).all()
        assert len(sectors) == 3
        session.close()

    def test_inserts_create_countries(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        from sqlalchemy.orm import sessionmaker
        Session = sessionmaker(bind=test_engine)
        session = Session()
        countries = session.query(Country).all()
        assert len(countries) == 3
        session.close()


class TestQueryData:
    """Tests for data querying."""

    def test_query_all(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        result = query_funding_data(test_engine)
        assert len(result) == 3

    def test_query_by_sector(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        result = query_funding_data(test_engine, sector="Artificial Intelligence")
        assert len(result) == 1
        assert result.iloc[0]["program_name"] == "AI Grant"

    def test_query_by_min_amount(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        result = query_funding_data(test_engine, min_amount=1_000_000)
        assert len(result) == 2

    def test_query_returns_dataframe(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        result = query_funding_data(test_engine)
        assert isinstance(result, pd.DataFrame)


class TestDatabaseStats:
    """Tests for database statistics."""

    def test_stats_after_insert(self, test_engine, sample_data):
        insert_records(test_engine, sample_data)
        stats = get_database_stats(test_engine)
        assert stats["total_programs"] == 3
        assert stats["total_sectors"] == 3
        assert stats["total_countries"] == 3
        assert stats["total_funding"] > 0

    def test_stats_empty_db(self, test_engine):
        stats = get_database_stats(test_engine)
        assert stats["total_programs"] == 0
