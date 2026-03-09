"""
Data Pipeline Module.

Orchestrates the end-to-end data pipeline:
1. Generate/load sample data
2. Clean and transform
3. Classify sectors with AI
4. Store in database
5. Provide data for dashboard

This module is used by the dashboard on startup to ensure
data is available.
"""

import logging
import os
import sys

import pandas as pd

# Add project root to sys.path for imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.ingestion.web_scrapers.funding_scraper import generate_sample_data, save_raw_data
from src.processing.data_cleaning.cleaner import clean_dataset
from src.processing.data_transformation.transformer import (
    transform_funding_data, save_processed_data,
    create_sector_summary, create_country_summary, create_yearly_summary,
)
from src.ai_analysis.sector_classification.classifier import SectorClassifier, detect_emerging_sectors
from src.database.repositories.funding_repository import (
    initialize_database, insert_records, query_funding_data, get_database_stats,
)

logger = logging.getLogger(__name__)

PROCESSED_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
RAW_DATA_DIR = os.path.join(PROJECT_ROOT, "data", "raw")


def run_pipeline(force_regenerate: bool = False) -> pd.DataFrame:
    """
    Execute the full data pipeline.

    Args:
        force_regenerate: If True, regenerate sample data even if processed data exists.

    Returns:
        Fully processed DataFrame ready for analysis.
    """
    processed_path = os.path.join(PROCESSED_DATA_DIR, "funding_programs_processed.csv")

    # Check if processed data already exists
    if not force_regenerate and os.path.exists(processed_path):
        logger.info("Loading existing processed data")
        df = pd.read_csv(processed_path)
        df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")
        return df

    logger.info("Running full data pipeline...")

    # Step 1: Generate sample data
    logger.info("Step 1: Generating sample data")
    raw_df = generate_sample_data()
    save_raw_data(raw_df, "sample_funding_programs.csv")

    # Step 2: Clean data
    logger.info("Step 2: Cleaning data")
    clean_df = clean_dataset(raw_df)

    # Step 3: Transform data
    logger.info("Step 3: Transforming data")
    transformed_df = transform_funding_data(clean_df)

    # Step 4: AI sector classification
    logger.info("Step 4: AI sector classification")
    classifier = SectorClassifier()
    transformed_df = classifier.classify_dataframe(transformed_df)

    # Step 5: Save processed data
    logger.info("Step 5: Saving processed data")
    save_processed_data(transformed_df, "funding_programs_processed.csv")

    # Step 6: Generate summary tables
    logger.info("Step 6: Generating summary tables")
    sector_summary = create_sector_summary(transformed_df)
    country_summary = create_country_summary(transformed_df)
    yearly_summary = create_yearly_summary(transformed_df)

    save_processed_data(sector_summary, "sector_summary.csv")
    save_processed_data(country_summary, "country_summary.csv")
    save_processed_data(yearly_summary, "yearly_summary.csv")

    # Step 7: Populate database
    logger.info("Step 7: Populating database")
    try:
        engine = initialize_database()
        insert_records(engine, transformed_df)
        stats = get_database_stats(engine)
        logger.info(f"Database stats: {stats}")
    except Exception as e:
        logger.warning(f"Database population skipped: {e}")

    # Step 8: Detect emerging sectors
    logger.info("Step 8: Detecting emerging sectors")
    emerging = detect_emerging_sectors(transformed_df)
    if not emerging.empty:
        save_processed_data(emerging, "emerging_sectors.csv")

    logger.info("Pipeline complete!")
    return transformed_df


def load_data() -> pd.DataFrame:
    """
    Load processed data, running the pipeline if needed.

    Returns:
        Processed DataFrame.
    """
    return run_pipeline(force_regenerate=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    df = run_pipeline(force_regenerate=True)
    print(f"\nPipeline complete. Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nSector distribution:\n{df['sector'].value_counts()}")
