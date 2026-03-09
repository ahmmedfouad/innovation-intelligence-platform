"""
Database Repository Layer.

Provides CRUD operations and query functions for the
Innovation Intelligence Platform database.
"""

import logging
import os
from typing import Optional
from datetime import datetime

import pandas as pd
from sqlalchemy import create_engine, func, desc
from sqlalchemy.orm import Session, sessionmaker

from src.database.models.schema import (
    Base, FundingProgram, Sector, Country, Organization, Investment, Application,
)

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "data", "innovation_platform.db")


def get_engine(database_url: Optional[str] = None):
    """
    Create a SQLAlchemy engine.

    Args:
        database_url: Database URL. Defaults to local SQLite.

    Returns:
        SQLAlchemy Engine.
    """
    if database_url is None:
        os.makedirs(os.path.dirname(DEFAULT_DB_PATH), exist_ok=True)
        database_url = f"sqlite:///{DEFAULT_DB_PATH}"

    engine = create_engine(database_url, echo=False)
    return engine


def initialize_database(database_url: Optional[str] = None):
    """
    Initialize the database and create all tables.

    Args:
        database_url: Optional database URL. Defaults to local SQLite.

    Returns:
        SQLAlchemy Engine.
    """
    engine = get_engine(database_url)
    create_tables(engine)
    logger.info("Database initialized successfully")
    return engine


def create_tables(engine):
    """Create all tables defined in the schema."""
    Base.metadata.create_all(engine)
    logger.info("All tables created")


def get_session(engine) -> Session:
    """Create a new database session."""
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()


def insert_records(engine, df: pd.DataFrame) -> int:
    """
    Insert funding program records from a DataFrame into the database.

    Creates or finds related sector and country records automatically.

    Args:
        engine: SQLAlchemy engine.
        df: DataFrame with funding program data.

    Returns:
        Number of records inserted.
    """
    session = get_session(engine)
    inserted = 0

    try:
        # Cache for sectors and countries
        sector_cache = {}
        country_cache = {}

        for _, row in df.iterrows():
            # Get or create sector
            sector_name = row.get("sector", "Other")
            if sector_name and sector_name != "None":
                if sector_name not in sector_cache:
                    sector = session.query(Sector).filter_by(name=sector_name).first()
                    if not sector:
                        sector = Sector(name=sector_name)
                        session.add(sector)
                        session.flush()
                    sector_cache[sector_name] = sector.id
                sector_id = sector_cache[sector_name]
            else:
                sector_id = None

            # Get or create country
            country_name = row.get("country", "Unknown")
            if country_name and country_name != "None":
                if country_name not in country_cache:
                    country = session.query(Country).filter_by(name=country_name).first()
                    if not country:
                        region = row.get("region", None)
                        country = Country(name=country_name, region=region)
                        session.add(country)
                        session.flush()
                    country_cache[country_name] = country.id
                country_id = country_cache[country_name]
            else:
                country_id = None

            # Parse deadline
            deadline = None
            if "deadline" in row and pd.notna(row["deadline"]):
                try:
                    deadline = pd.to_datetime(row["deadline"])
                except Exception:
                    deadline = None

            # Create funding program record
            program = FundingProgram(
                program_name=str(row.get("program_name", "")),
                description=str(row.get("description", "")) if pd.notna(row.get("description")) else None,
                funding_amount=float(row.get("funding_amount", 0)),
                currency=str(row.get("currency", "USD")),
                funding_tier=str(row.get("funding_tier", "")) if pd.notna(row.get("funding_tier")) else None,
                eligibility=str(row.get("eligibility", "")) if pd.notna(row.get("eligibility")) else None,
                deadline=deadline,
                deadline_year=int(row["deadline_year"]) if pd.notna(row.get("deadline_year")) else None,
                is_active=bool(row.get("is_active", True)),
                source=str(row.get("source", "")) if pd.notna(row.get("source")) else None,
                sector_id=sector_id,
                country_id=country_id,
            )
            session.add(program)
            inserted += 1

        session.commit()
        logger.info(f"Inserted {inserted} funding programs into database")

    except Exception as e:
        session.rollback()
        logger.error(f"Error inserting records: {e}")
        raise
    finally:
        session.close()

    return inserted


def query_funding_data(
    engine,
    sector: Optional[str] = None,
    country: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    active_only: bool = False,
    limit: int = 1000,
) -> pd.DataFrame:
    """
    Query funding programs with optional filters.

    Args:
        engine: SQLAlchemy engine.
        sector: Filter by sector name.
        country: Filter by country name.
        min_amount: Minimum funding amount.
        max_amount: Maximum funding amount.
        active_only: Only return active programs.
        limit: Maximum records to return.

    Returns:
        DataFrame of matching funding programs.
    """
    session = get_session(engine)

    try:
        query = session.query(
            FundingProgram.id,
            FundingProgram.program_name,
            FundingProgram.description,
            FundingProgram.funding_amount,
            FundingProgram.currency,
            FundingProgram.funding_tier,
            FundingProgram.eligibility,
            FundingProgram.deadline,
            FundingProgram.deadline_year,
            FundingProgram.is_active,
            FundingProgram.source,
            Sector.name.label("sector"),
            Country.name.label("country"),
            Country.region.label("region"),
        ).outerjoin(Sector, FundingProgram.sector_id == Sector.id
        ).outerjoin(Country, FundingProgram.country_id == Country.id)

        if sector:
            query = query.filter(Sector.name == sector)
        if country:
            query = query.filter(Country.name == country)
        if min_amount is not None:
            query = query.filter(FundingProgram.funding_amount >= min_amount)
        if max_amount is not None:
            query = query.filter(FundingProgram.funding_amount <= max_amount)
        if active_only:
            query = query.filter(FundingProgram.is_active == True)

        query = query.order_by(desc(FundingProgram.funding_amount)).limit(limit)

        results = query.all()
        columns = [
            "id", "program_name", "description", "funding_amount", "currency",
            "funding_tier", "eligibility", "deadline", "deadline_year",
            "is_active", "source", "sector", "country", "region",
        ]
        df = pd.DataFrame(results, columns=columns)

    except Exception as e:
        logger.error(f"Error querying data: {e}")
        df = pd.DataFrame()
    finally:
        session.close()

    return df


def get_database_stats(engine) -> dict:
    """
    Get summary statistics about the database contents.

    Args:
        engine: SQLAlchemy engine.

    Returns:
        Dictionary with counts and summaries.
    """
    session = get_session(engine)

    try:
        stats = {
            "total_programs": session.query(func.count(FundingProgram.id)).scalar() or 0,
            "total_sectors": session.query(func.count(Sector.id)).scalar() or 0,
            "total_countries": session.query(func.count(Country.id)).scalar() or 0,
            "total_organizations": session.query(func.count(Organization.id)).scalar() or 0,
            "total_funding": session.query(func.sum(FundingProgram.funding_amount)).scalar() or 0,
            "avg_funding": session.query(func.avg(FundingProgram.funding_amount)).scalar() or 0,
            "active_programs": session.query(func.count(FundingProgram.id)).filter(
                FundingProgram.is_active == True
            ).scalar() or 0,
        }
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        stats = {}
    finally:
        session.close()

    return stats
