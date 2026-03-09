"""
Sector Classification Module.

Uses NLP and ML techniques to classify funding programs
into technology sectors based on their descriptions.
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.ai_analysis.text_processing.text_processor import clean_text, tokenize

logger = logging.getLogger(__name__)

# Sector keyword profiles for classification
SECTOR_PROFILES = {
    "Artificial Intelligence": [
        "artificial intelligence", "machine learning", "deep learning",
        "neural network", "natural language processing", "computer vision",
        "reinforcement learning", "generative ai", "large language model",
        "predictive analytics", "autonomous systems", "data science",
        "algorithm", "pattern recognition", "cognitive computing",
    ],
    "Renewable Energy": [
        "renewable energy", "solar power", "wind energy", "hydropower",
        "geothermal", "biomass", "energy storage", "battery technology",
        "carbon neutral", "net zero", "energy transition", "clean energy",
        "photovoltaic", "green hydrogen", "sustainable fuel",
    ],
    "HealthTech": [
        "health technology", "digital health", "telemedicine", "medical device",
        "electronic health record", "patient care", "clinical trial",
        "pharmaceutical", "drug discovery", "diagnostics", "wearable health",
        "mental health", "healthcare delivery", "medical imaging", "precision medicine",
    ],
    "AgriTech": [
        "agriculture technology", "precision farming", "smart agriculture",
        "crop yield", "soil monitoring", "food security", "vertical farming",
        "livestock management", "agricultural drone", "food supply chain",
        "irrigation technology", "seed technology", "plant science",
    ],
    "FinTech": [
        "financial technology", "digital payment", "blockchain finance",
        "peer lending", "digital banking", "insurance technology",
        "regulatory technology", "wealth management", "cryptocurrency",
        "mobile payment", "financial inclusion", "credit scoring",
    ],
    "Cybersecurity": [
        "cybersecurity", "information security", "threat detection",
        "vulnerability assessment", "zero trust", "encryption",
        "identity management", "security operations", "incident response",
        "penetration testing", "malware", "data privacy", "compliance",
    ],
    "Biotechnology": [
        "biotechnology", "genomics", "gene therapy", "crispr",
        "synthetic biology", "bioinformatics", "protein engineering",
        "cell therapy", "bioprocessing", "molecular biology",
        "vaccine development", "biomarker", "tissue engineering",
    ],
    "CleanTech": [
        "clean technology", "environmental", "sustainability",
        "waste management", "water treatment", "recycling",
        "circular economy", "pollution control", "carbon capture",
        "environmental monitoring", "green building", "eco",
    ],
    "EdTech": [
        "education technology", "e-learning", "online learning",
        "adaptive learning", "learning management", "educational content",
        "skill development", "training platform", "virtual classroom",
        "assessment technology", "gamification learning",
    ],
    "SpaceTech": [
        "space technology", "satellite", "launch vehicle",
        "space exploration", "orbital", "remote sensing",
        "space communication", "asteroid", "space station",
        "rocket propulsion", "space debris",
    ],
    "Quantum Computing": [
        "quantum computing", "quantum algorithm", "qubit",
        "quantum cryptography", "quantum sensing", "quantum simulation",
        "quantum supremacy", "quantum error correction",
    ],
    "Robotics": [
        "robotics", "autonomous robot", "industrial automation",
        "drone technology", "human robot interaction", "robotic process",
        "collaborative robot", "service robot", "robot arm",
    ],
    "IoT": [
        "internet of things", "connected device", "smart sensor",
        "edge computing", "embedded system", "smart home",
        "industrial iot", "sensor network", "device management",
    ],
    "Blockchain": [
        "blockchain", "distributed ledger", "smart contract",
        "decentralized", "tokenization", "consensus mechanism",
        "web3", "defi", "digital asset", "nft",
    ],
    "Advanced Manufacturing": [
        "advanced manufacturing", "3d printing", "additive manufacturing",
        "industry 4.0", "smart factory", "cnc", "digital twin",
        "supply chain optimization", "materials science", "nanotechnology",
    ],
}


class SectorClassifier:
    """Classifies funding programs into technology sectors using TF-IDF."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.sector_vectors = None
        self.sector_names = list(SECTOR_PROFILES.keys())
        self._fit_profiles()

    def _fit_profiles(self):
        """Fit the TF-IDF vectorizer on sector profiles."""
        # Create profile documents
        profile_docs = []
        for sector_name in self.sector_names:
            profile_text = " ".join(SECTOR_PROFILES[sector_name])
            profile_docs.append(profile_text)

        # Fit vectorizer on all profiles plus some padding
        all_docs = profile_docs.copy()
        self.vectorizer.fit(all_docs)

        # Transform sector profiles
        self.sector_vectors = self.vectorizer.transform(profile_docs)

    def classify_sector(self, text: str, threshold: float = 0.05) -> tuple[str, float]:
        """
        Classify a single text into a technology sector.

        Args:
            text: Program description text.
            threshold: Minimum similarity score to assign a sector.

        Returns:
            Tuple of (sector_name, confidence_score).
        """
        if not text or not isinstance(text, str):
            return "Other", 0.0

        cleaned = clean_text(text)
        if not cleaned:
            return "Other", 0.0

        try:
            text_vector = self.vectorizer.transform([cleaned])
            similarities = cosine_similarity(text_vector, self.sector_vectors).flatten()

            best_idx = np.argmax(similarities)
            best_score = similarities[best_idx]

            if best_score >= threshold:
                return self.sector_names[best_idx], float(best_score)
            else:
                return "Other", float(best_score)
        except Exception as e:
            logger.error(f"Classification error: {e}")
            return "Other", 0.0

    def classify_dataframe(self, df: pd.DataFrame, text_column: str = "description") -> pd.DataFrame:
        """
        Classify all programs in a DataFrame.

        Args:
            df: DataFrame with text data.
            text_column: Column containing description text.

        Returns:
            DataFrame with added 'ai_sector' and 'ai_confidence' columns.
        """
        if text_column not in df.columns:
            logger.warning(f"Column '{text_column}' not found in DataFrame")
            return df

        sectors = []
        confidences = []

        for _, row in df.iterrows():
            text = str(row[text_column]) if pd.notna(row[text_column]) else ""
            sector, confidence = self.classify_sector(text)
            sectors.append(sector)
            confidences.append(confidence)

        df["ai_sector"] = sectors
        df["ai_confidence"] = confidences

        logger.info(f"Classified {len(df)} programs into {df['ai_sector'].nunique()} sectors")
        return df


def detect_emerging_sectors(df: pd.DataFrame, min_growth_rate: float = 0.2) -> pd.DataFrame:
    """
    Detect emerging sectors by analyzing growth patterns.

    Identifies sectors with increasing program counts and funding
    growth year-over-year.

    Args:
        df: DataFrame with sector and year data.
        min_growth_rate: Minimum growth rate to be classified as emerging.

    Returns:
        DataFrame with emerging sector analysis.
    """
    if df.empty or "sector" not in df.columns or "deadline_year" not in df.columns:
        return pd.DataFrame()

    # Remove rows without valid years
    analysis_df = df.dropna(subset=["deadline_year"])
    analysis_df = analysis_df[analysis_df["deadline_year"] > 0]

    # Group by sector and year
    yearly_sector = analysis_df.groupby(["sector", "deadline_year"]).agg(
        program_count=("program_name", "count"),
        total_funding=("funding_amount", "sum"),
    ).reset_index()

    # Calculate year-over-year growth
    emerging = []
    for sector in yearly_sector["sector"].unique():
        sector_data = yearly_sector[yearly_sector["sector"] == sector].sort_values("deadline_year")

        if len(sector_data) >= 2:
            # Calculate growth rates
            sector_data["count_growth"] = sector_data["program_count"].pct_change()
            sector_data["funding_growth"] = sector_data["total_funding"].pct_change()

            avg_count_growth = sector_data["count_growth"].mean()
            avg_funding_growth = sector_data["funding_growth"].mean()
            latest_count = sector_data["program_count"].iloc[-1]
            total_funding = sector_data["total_funding"].sum()

            emerging.append({
                "sector": sector,
                "avg_program_growth": avg_count_growth,
                "avg_funding_growth": avg_funding_growth,
                "latest_program_count": latest_count,
                "total_funding": total_funding,
                "is_emerging": avg_count_growth >= min_growth_rate or avg_funding_growth >= min_growth_rate,
            })

    result = pd.DataFrame(emerging)
    if not result.empty:
        result = result.sort_values("avg_funding_growth", ascending=False)

    logger.info(f"Found {result['is_emerging'].sum() if not result.empty else 0} emerging sectors")
    return result
