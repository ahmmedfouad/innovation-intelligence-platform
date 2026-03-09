"""
API Collector for funding-related data from public APIs.

Provides standardized interfaces for collecting data from
various funding and innovation data APIs.
"""

import logging
import os
import json
from datetime import datetime
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")

DEFAULT_HEADERS = {
    "Accept": "application/json",
    "User-Agent": "InnovationIntelligencePlatform/1.0",
}


class FundingAPICollector:
    """Collects funding data from public APIs."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("FUNDING_API_KEY")
        self.session = requests.Session()
        self.session.headers.update(DEFAULT_HEADERS)

    def collect_world_bank_projects(self, max_results: int = 100) -> pd.DataFrame:
        """
        Collect project data from the World Bank API.

        Args:
            max_results: Maximum number of results to retrieve.

        Returns:
            DataFrame of World Bank projects.
        """
        url = "https://search.worldbank.org/api/v2/projects"
        params = {
            "format": "json",
            "rows": min(max_results, 50),
            "os": 0,
        }

        all_records = []
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            projects = data.get("projects", {})
            for proj_id, project in projects.items():
                if isinstance(project, dict):
                    record = {
                        "program_name": project.get("project_name", ""),
                        "funding_amount": project.get("totalamt", 0),
                        "sector": project.get("sector1", {}).get("Name", "") if isinstance(project.get("sector1"), dict) else "",
                        "country": project.get("countryname", ""),
                        "description": project.get("project_abstract", ""),
                        "source": "World Bank",
                        "deadline": project.get("closingdate", ""),
                        "eligibility": "Sovereign governments",
                        "scraped_at": datetime.utcnow().isoformat(),
                    }
                    all_records.append(record)

            logger.info(f"Collected {len(all_records)} World Bank projects")

        except requests.RequestException as e:
            logger.error(f"Error collecting World Bank data: {e}")

        return pd.DataFrame(all_records)

    def collect_from_json_source(self, url: str, source_name: str, mapping: dict) -> pd.DataFrame:
        """
        Generic JSON API collector with field mapping.

        Args:
            url: API endpoint URL.
            source_name: Name for provenance tracking.
            mapping: Dict mapping standard field names to API field paths.

        Returns:
            DataFrame of collected records.
        """
        records = []
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            items = data if isinstance(data, list) else data.get("results", data.get("data", []))

            for item in items:
                record = {"source": source_name, "scraped_at": datetime.utcnow().isoformat()}
                for standard_field, api_path in mapping.items():
                    keys = api_path.split(".")
                    value = item
                    for key in keys:
                        if isinstance(value, dict):
                            value = value.get(key)
                        else:
                            value = None
                            break
                    record[standard_field] = value
                records.append(record)

            logger.info(f"Collected {len(records)} records from {source_name}")

        except Exception as e:
            logger.error(f"Error collecting from {source_name}: {e}")

        return pd.DataFrame(records)

    def save_collected_data(self, df: pd.DataFrame, source_name: str) -> str:
        """Save collected API data to raw data directory."""
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"api_{source_name.lower().replace(' ', '_')}_{timestamp}.csv"
        filepath = os.path.join(RAW_DATA_DIR, filename)
        df.to_csv(filepath, index=False)
        logger.info(f"Saved API data to {filepath}")
        return filepath
