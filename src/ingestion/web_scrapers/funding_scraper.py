"""
Web Scraping Engine for Innovation Funding Programs.

Collects funding and grant opportunities from public innovation
and research funding portals.
"""

import logging
import re
import time
import json
import os
from datetime import datetime
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Default headers to mimic a real browser
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# Base directory for data storage
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")


def parse_funding_amount(text: str) -> Optional[float]:
    """
    Parse a funding amount string into a numeric value (USD).

    Handles formats like:
    - "$1,000,000"
    - "€500K"
    - "Up to $2M"
    - "$50,000 - $200,000"

    Args:
        text: Raw funding amount string.

    Returns:
        Parsed numeric amount in USD, or None if unparseable.
    """
    if not text or not isinstance(text, str):
        return None

    text = text.strip().upper()

    # Currency conversion approximations
    currency_multipliers = {
        "$": 1.0,
        "€": 1.08,
        "£": 1.27,
        "¥": 0.0067,
        "CHF": 1.13,
        "CAD": 0.74,
        "AUD": 0.65,
    }

    multiplier = 1.0
    for symbol, rate in currency_multipliers.items():
        if symbol in text:
            multiplier = rate
            break

    # Handle K/M/B suffixes
    suffix_map = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}

    # Extract all numbers
    numbers = re.findall(r"[\d,]+\.?\d*", text.replace(",", ""))
    if not numbers:
        return None

    # Use the largest number found (for ranges like "$50,000 - $200,000")
    values = []
    for num_str in numbers:
        try:
            value = float(num_str)
            # Check for suffix
            for suffix, factor in suffix_map.items():
                if suffix in text:
                    value *= factor
                    break
            values.append(value)
        except ValueError:
            continue

    if not values:
        return None

    # Return the maximum value (upper bound for ranges)
    return max(values) * multiplier


def extract_program_data(soup, source_name: str) -> list[dict]:
    """
    Extract structured funding program data from a parsed HTML page.

    Searches for common HTML patterns used by funding portals including
    tables, card layouts, and list-based layouts.

    Args:
        soup: Parsed BeautifulSoup object.
        source_name: Name of the data source for provenance.

    Returns:
        List of dictionaries containing program data.
    """
    programs = []

    # Strategy 1: Look for table-based data
    tables = soup.find_all("table")
    for table in tables:
        rows = table.find_all("tr")
        headers = []
        for th in rows[0].find_all(["th", "td"]) if rows else []:
            headers.append(th.get_text(strip=True).lower())

        for row in rows[1:]:
            cells = row.find_all(["td", "th"])
            if len(cells) >= 2:
                program = {
                    "program_name": cells[0].get_text(strip=True) if len(cells) > 0 else None,
                    "funding_amount": parse_funding_amount(
                        cells[1].get_text(strip=True)
                    ) if len(cells) > 1 else None,
                    "sector": cells[2].get_text(strip=True) if len(cells) > 2 else None,
                    "eligibility": cells[3].get_text(strip=True) if len(cells) > 3 else None,
                    "country": cells[4].get_text(strip=True) if len(cells) > 4 else None,
                    "deadline": cells[5].get_text(strip=True) if len(cells) > 5 else None,
                    "description": cells[6].get_text(strip=True) if len(cells) > 6 else None,
                    "source": source_name,
                    "scraped_at": datetime.utcnow().isoformat(),
                }
                programs.append(program)

    # Strategy 2: Look for card-based layouts
    cards = soup.find_all(["div", "article"], class_=re.compile(
        r"(card|grant|funding|program|opportunity|result)", re.I
    ))
    for card in cards:
        title_el = card.find(["h2", "h3", "h4", "a", "strong"])
        desc_el = card.find(["p", "div"], class_=re.compile(r"(desc|summary|text|body)", re.I))
        amount_el = card.find(text=re.compile(r"[\$€£]\s*[\d,]+", re.I))

        program = {
            "program_name": title_el.get_text(strip=True) if title_el else None,
            "funding_amount": parse_funding_amount(str(amount_el)) if amount_el else None,
            "sector": None,
            "eligibility": None,
            "country": None,
            "deadline": None,
            "description": desc_el.get_text(strip=True) if desc_el else None,
            "source": source_name,
            "scraped_at": datetime.utcnow().isoformat(),
        }
        if program["program_name"]:
            programs.append(program)

    # Strategy 3: look for list items
    if not programs:
        items = soup.find_all("li", class_=re.compile(r"(grant|fund|program|item)", re.I))
        for item in items:
            link = item.find("a")
            program = {
                "program_name": link.get_text(strip=True) if link else item.get_text(strip=True)[:200],
                "funding_amount": None,
                "sector": None,
                "eligibility": None,
                "country": None,
                "deadline": None,
                "description": item.get_text(strip=True)[:500],
                "source": source_name,
                "scraped_at": datetime.utcnow().isoformat(),
            }
            if program["program_name"]:
                programs.append(program)

    logger.info(f"Extracted {len(programs)} programs from {source_name}")
    return programs


def scrape_funding_programs(
    urls: list[dict] | None = None,
    max_pages: int = 5,
    delay: float = 1.5,
) -> pd.DataFrame:
    """
    Scrape funding programs from a list of URLs.

    Args:
        urls: List of dicts with 'url', 'name', and optional 'pagination_param' keys.
              If None, uses built-in demo source list.
        max_pages: Maximum pages to scrape per source for pagination.
        delay: Delay between requests in seconds (polite scraping).

    Returns:
        DataFrame containing all scraped funding programs.
    """
    if urls is None:
        urls = _get_default_sources()

    import requests
    from bs4 import BeautifulSoup

    all_programs = []

    for source in urls:
        url = source["url"]
        name = source.get("name", url)
        pagination_param = source.get("pagination_param", "page")

        logger.info(f"Scraping source: {name} ({url})")

        for page in range(1, max_pages + 1):
            try:
                page_url = f"{url}?{pagination_param}={page}" if page > 1 else url
                response = requests.get(page_url, headers=DEFAULT_HEADERS, timeout=30)
                response.raise_for_status()

                soup = BeautifulSoup(response.text, "lxml")
                programs = extract_program_data(soup, name)

                if not programs:
                    logger.info(f"No more results on page {page} for {name}")
                    break

                all_programs.extend(programs)
                logger.info(f"Page {page}: collected {len(programs)} programs from {name}")

                time.sleep(delay)

            except requests.RequestException as e:
                logger.error(f"Error scraping {name} page {page}: {e}")
                break
            except Exception as e:
                logger.error(f"Unexpected error scraping {name}: {e}")
                break

    df = pd.DataFrame(all_programs)
    logger.info(f"Total programs scraped: {len(df)}")
    return df


def clean_scraped_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform initial cleaning on scraped data.

    Args:
        df: Raw scraped DataFrame.

    Returns:
        Cleaned DataFrame.
    """
    if df.empty:
        return df

    # Remove rows with no program name
    df = df.dropna(subset=["program_name"])

    # Remove exact duplicates
    df = df.drop_duplicates(subset=["program_name", "source"], keep="first")

    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include=["object"]).columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    # Reset index
    df = df.reset_index(drop=True)

    logger.info(f"Cleaned data: {len(df)} unique programs remaining")
    return df


def save_raw_data(df: pd.DataFrame, filename: str = None) -> str:
    """
    Save raw scraped data to the data/raw directory.

    Args:
        df: DataFrame to save.
        filename: Optional filename. Auto-generated if not provided.

    Returns:
        Path to saved file.
    """
    if filename is None:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"funding_programs_{timestamp}.csv"

    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    filepath = os.path.join(RAW_DATA_DIR, filename)
    df.to_csv(filepath, index=False)
    logger.info(f"Saved raw data to {filepath}")
    return filepath


def _get_default_sources() -> list[dict]:
    """Return default list of global funding sources."""

    return [

        {
            "url": "https://www.grants.gov/web/grants/search-grants.html",
            "name": "Grants.gov",
            "pagination_param": "page",
        },

        {
            "url": "https://ec.europa.eu/info/funding-tenders/opportunities/portal",
            "name": "EU Funding & Tenders",
            "pagination_param": "page",
        },

        {
            "url": "https://www.worldbank.org/en/projects-operations",
            "name": "World Bank Projects",
            "pagination_param": "page",
        },

        {
            "url": "https://www.ukri.org/opportunity/",
            "name": "UKRI Opportunities",
            "pagination_param": "page",
        },

        {
            "url": "https://www.nsf.gov/funding/opportunities",
            "name": "NSF Funding Opportunities",
            "pagination_param": "page",
        },

        {
            "url": "https://innovationnorway.no/funding",
            "name": "Innovation Norway",
            "pagination_param": "page",
        },

        {
            "url": "https://www.enterprisesg.gov.sg/financial-assistance",
            "name": "Enterprise Singapore",
            "pagination_param": "page",
        },

        {
            "url": "https://www.darpa.mil/work-with-us/opportunities",
            "name": "DARPA Programs",
            "pagination_param": "page",
        },

        {
            "url": "https://www.csiro.au/en/work-with-us/funding-programs",
            "name": "CSIRO Australia",
            "pagination_param": "page",
        },

    ]

def generate_sample_data() -> pd.DataFrame:
    """
    Generate realistic sample funding program data for demonstration
    and development purposes when live scraping is not available.

    Returns:
        DataFrame with sample funding programs.
    """
    import random
    import numpy as np

    random.seed(42)
    np.random.seed(42)

    sectors = [
        "Artificial Intelligence", "Renewable Energy", "HealthTech",
        "AgriTech", "FinTech", "Cybersecurity", "Biotechnology",
        "CleanTech", "EdTech", "SpaceTech", "Quantum Computing",
        "Robotics", "IoT", "Blockchain", "Advanced Manufacturing",
    ]

    countries = [
        "United States", "United Kingdom", "Germany", "France", "Canada",
        "Australia", "Japan", "South Korea", "Singapore", "Netherlands",
        "Sweden", "Switzerland", "Palestine", "India", "Brazil",
        "China", "Kenya", "Nigeria", "South Africa", "UAE",
    ]

    sources = [
        "Grants.gov", "EU Horizon Europe", "World Bank",
        "UKRI", "NSF", "DARPA", "DFG Germany",
        "Innovation Norway", "Enterprise Singapore", "CSIRO Australia",
    ]

    program_templates = [
        "{sector} Innovation Grant",
        "Global {sector} Research Fund",
        "{sector} Startup Accelerator",
        "National {sector} Development Program",
        "{sector} Technology Challenge",
        "International {sector} Fellowship",
        "{sector} Commercialization Grant",
        "{sector} Scale-Up Fund",
        "Digital {sector} Initiative",
        "Green {sector} Innovation Award",
        "{sector} Public-Private Partnership Fund",
        "Advanced {sector} Research Program",
        "{sector} SME Support Scheme",
        "Emerging {sector} Investment Fund",
        "Strategic {sector} Alliance Grant",
    ]

    descriptions = [
        "This program supports cutting-edge research and development in {sector}, "
        "providing funding for innovative projects that address global challenges. "
        "Eligible applicants include startups, SMEs, and research institutions.",

        "A competitive grant program designed to accelerate {sector} innovation. "
        "The fund supports proof-of-concept development, prototype testing, and "
        "market validation for transformative technologies.",

        "Supporting the next generation of {sector} solutions through strategic "
        "investment. Focuses on projects with high commercial potential and "
        "scalable impact across multiple markets.",

        "This initiative provides comprehensive funding for {sector} ventures "
        "at various stages of development. Includes mentorship, networking "
        "opportunities, and access to industry partners.",

        "Dedicated to advancing {sector} capabilities through collaborative "
        "research partnerships between academia and industry. Supports both "
        "fundamental research and applied development.",
    ]

    eligibility_options = [
        "Startups (0-5 years), SMEs, Research Institutions",
        "Registered companies, Universities, Non-profits",
        "Early-stage startups, Technology developers",
        "SMEs with <250 employees, Research consortia",
        "Any registered organization in eligible countries",
        "Technology startups with working prototype",
        "Academic researchers, Spin-off companies",
    ]

    programs = []
    for i in range(250):
        sector = random.choice(sectors)
        template = random.choice(program_templates)
        desc_template = random.choice(descriptions)
        country = random.choice(countries)
        source = random.choice(sources)

        # Generate realistic funding amounts (log-normal distribution)
        base_amount = np.random.lognormal(mean=12, sigma=1.5)
        funding_amount = round(base_amount / 1000) * 1000  # Round to nearest thousand
        funding_amount = max(10_000, min(funding_amount, 50_000_000))  # Clamp range

        # Generate deadline dates (2025-2027)
        year = random.choice([2025, 2026, 2027])
        month = random.randint(1, 12)
        day = random.randint(1, 28)
        deadline = f"{year}-{month:02d}-{day:02d}"

        programs.append({
            "program_name": template.format(sector=sector),
            "funding_amount": funding_amount,
            "sector": sector,
            "eligibility": random.choice(eligibility_options),
            "country": country,
            "deadline": deadline,
            "description": desc_template.format(sector=sector),
            "source": source,
            "scraped_at": datetime.utcnow().isoformat(),
        })

    df = pd.DataFrame(programs)
    logger.info(f"Generated {len(df)} sample funding programs")
    return df


if __name__ == "__main__":
    # Generate sample data for development
    df = generate_sample_data()
    df = clean_scraped_data(df)
    filepath = save_raw_data(df, "sample_funding_programs.csv")
    print(f"Sample data saved to: {filepath}")
    print(f"Shape: {df.shape}")
    print(df.head())
