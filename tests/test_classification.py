"""
Tests for the AI sector classification module.
"""

import pytest
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ai_analysis.sector_classification.classifier import (
    SectorClassifier, detect_emerging_sectors,
)
from src.ai_analysis.text_processing.text_processor import (
    clean_text, tokenize, extract_keywords, compute_text_similarity,
)


class TestTextProcessor:
    """Tests for text processing functions."""

    def test_clean_text_lowercases(self):
        result = clean_text("HELLO World")
        assert result == "hello world"

    def test_clean_text_removes_urls(self):
        result = clean_text("Visit https://example.com for details")
        assert "https" not in result
        assert "example" not in result

    def test_clean_text_handles_empty(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_tokenize_removes_stopwords(self):
        tokens = tokenize("This is a test of the tokenizer with artificial intelligence")
        assert "this" not in tokens
        assert "artificial" in tokens

    def test_tokenize_removes_short_tokens(self):
        tokens = tokenize("I am at the AI lab doing ML work")
        for token in tokens:
            assert len(token) >= 3

    def test_extract_keywords(self):
        text = "artificial intelligence machine learning deep learning artificial intelligence"
        keywords = extract_keywords(text)
        assert len(keywords) > 0
        assert keywords[0][0] == "artificial"

    def test_text_similarity_identical(self):
        score = compute_text_similarity(
            "artificial intelligence machine learning",
            "artificial intelligence machine learning"
        )
        assert score == 1.0

    def test_text_similarity_different(self):
        score = compute_text_similarity(
            "artificial intelligence",
            "renewable energy solar power"
        )
        assert score < 0.5


class TestSectorClassifier:
    """Tests for sector classification."""

    @pytest.fixture
    def classifier(self):
        return SectorClassifier()

    def test_classify_ai_text(self, classifier):
        sector, confidence = classifier.classify_sector(
            "This program funds artificial intelligence and machine learning research "
            "including deep learning, neural networks, and natural language processing."
        )
        assert sector == "Artificial Intelligence"
        assert confidence > 0

    def test_classify_renewable_energy(self, classifier):
        sector, confidence = classifier.classify_sector(
            "Investment in solar power, wind energy, and renewable energy infrastructure "
            "for sustainable development and carbon neutral targets."
        )
        assert sector == "Renewable Energy"
        assert confidence > 0

    def test_classify_empty_text(self, classifier):
        sector, confidence = classifier.classify_sector("")
        assert sector == "Other"
        assert confidence == 0.0

    def test_classify_dataframe(self, classifier):
        df = pd.DataFrame({
            "description": [
                "Funding for AI and machine learning projects",
                "Solar and wind energy research grants",
                "Healthcare technology and digital health solutions",
            ],
            "program_name": ["AI Fund", "Energy Grant", "Health Tech"],
        })
        result = classifier.classify_dataframe(df)
        assert "ai_sector" in result.columns
        assert "ai_confidence" in result.columns
        assert len(result) == 3


class TestEmergingSectors:
    """Tests for emerging sector detection."""

    def test_detect_emerging(self):
        df = pd.DataFrame({
            "sector": ["AI"] * 6 + ["HealthTech"] * 3,
            "deadline_year": [2024, 2024, 2025, 2025, 2026, 2026, 2024, 2025, 2026],
            "program_name": [f"Program {i}" for i in range(9)],
            "funding_amount": [100_000, 200_000, 300_000, 400_000, 500_000, 600_000, 100_000, 100_000, 100_000],
        })
        result = detect_emerging_sectors(df)
        assert len(result) > 0
        assert "is_emerging" in result.columns

    def test_empty_input(self):
        result = detect_emerging_sectors(pd.DataFrame())
        assert result.empty
