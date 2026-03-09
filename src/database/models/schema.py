"""
SQLAlchemy ORM Models for the Innovation Intelligence Platform.

Defines the relational schema for funding programs, organizations,
countries, sectors, investments, and applications.
PostgreSQL-ready, with SQLite for local development.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Column, Integer, String, Float, Text, DateTime, Boolean,
    ForeignKey, Index, UniqueConstraint, create_engine,
)
from sqlalchemy.orm import DeclarativeBase, relationship, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


class Country(Base):
    """Country lookup table."""
    __tablename__ = "countries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    iso_code: Mapped[Optional[str]] = mapped_column(String(3), nullable=True)
    region: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    continent: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)

    # Relationships
    funding_programs = relationship("FundingProgram", back_populates="country_rel")
    organizations = relationship("Organization", back_populates="country_rel")

    def __repr__(self):
        return f"<Country(id={self.id}, name='{self.name}')>"


class Sector(Base):
    """Technology/industry sector lookup table."""
    __tablename__ = "sectors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(200), unique=True, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    parent_sector_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("sectors.id"), nullable=True)
    is_emerging: Mapped[bool] = mapped_column(Boolean, default=False)

    # Self-referential relationship for sub-sectors
    parent_sector = relationship("Sector", remote_side="Sector.id")
    funding_programs = relationship("FundingProgram", back_populates="sector_rel")

    def __repr__(self):
        return f"<Sector(id={self.id}, name='{self.name}')>"


class Organization(Base):
    """Organizations that provide or receive funding."""
    __tablename__ = "organizations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(500), nullable=False)
    org_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # Government, NGO, VC, etc.
    website: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    country_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("countries.id"), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    country_rel = relationship("Country", back_populates="organizations")
    funding_programs = relationship("FundingProgram", back_populates="organization_rel")

    __table_args__ = (
        Index("idx_org_name", "name"),
        Index("idx_org_type", "org_type"),
    )

    def __repr__(self):
        return f"<Organization(id={self.id}, name='{self.name}')>"


class FundingProgram(Base):
    """Central table for funding programs and grants."""
    __tablename__ = "funding_programs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    program_name: Mapped[str] = mapped_column(String(500), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    funding_amount: Mapped[float] = mapped_column(Float, default=0.0)
    currency: Mapped[str] = mapped_column(String(10), default="USD")
    funding_tier: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    eligibility: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    deadline: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    deadline_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    source: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)

    # Foreign keys
    sector_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("sectors.id"), nullable=True)
    country_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("countries.id"), nullable=True)
    organization_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("organizations.id"), nullable=True)

    # Metadata
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    sector_rel = relationship("Sector", back_populates="funding_programs")
    country_rel = relationship("Country", back_populates="funding_programs")
    organization_rel = relationship("Organization", back_populates="funding_programs")
    investments = relationship("Investment", back_populates="funding_program")
    applications = relationship("Application", back_populates="funding_program")

    __table_args__ = (
        Index("idx_fp_sector", "sector_id"),
        Index("idx_fp_country", "country_id"),
        Index("idx_fp_deadline", "deadline"),
        Index("idx_fp_amount", "funding_amount"),
        Index("idx_fp_active", "is_active"),
    )

    def __repr__(self):
        return f"<FundingProgram(id={self.id}, name='{self.program_name}')>"


class Investment(Base):
    """Tracks investment/disbursement records."""
    __tablename__ = "investments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    funding_program_id: Mapped[int] = mapped_column(Integer, ForeignKey("funding_programs.id"), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    currency: Mapped[str] = mapped_column(String(10), default="USD")
    investment_date: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    investment_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)  # Grant, Equity, Loan
    recipient_name: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    funding_program = relationship("FundingProgram", back_populates="investments")

    __table_args__ = (
        Index("idx_inv_program", "funding_program_id"),
        Index("idx_inv_date", "investment_date"),
    )

    def __repr__(self):
        return f"<Investment(id={self.id}, amount={self.amount})>"


class Application(Base):
    """Tracks application/submission records."""
    __tablename__ = "applications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    funding_program_id: Mapped[int] = mapped_column(Integer, ForeignKey("funding_programs.id"), nullable=False)
    applicant_name: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(50), default="submitted")  # submitted, under_review, approved, rejected
    submitted_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    decision_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    requested_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    approved_amount: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    # Relationships
    funding_program = relationship("FundingProgram", back_populates="applications")

    __table_args__ = (
        Index("idx_app_program", "funding_program_id"),
        Index("idx_app_status", "status"),
    )

    def __repr__(self):
        return f"<Application(id={self.id}, applicant='{self.applicant_name}')>"
