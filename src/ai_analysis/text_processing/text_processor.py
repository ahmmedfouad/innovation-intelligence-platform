"""
Text Processing Module for NLP Analysis.

Provides text cleaning, tokenization, keyword extraction,
and vectorization capabilities for funding descriptions.
"""

import logging
import re
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)

# Common English stop words
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "this", "that",
    "these", "those", "it", "its", "not", "no", "nor", "as", "if", "then",
    "than", "too", "very", "just", "about", "above", "after", "again",
    "all", "also", "am", "any", "because", "before", "between", "both",
    "during", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "up", "out", "over", "under", "into",
    "through", "which", "while", "who", "whom", "what", "when", "where",
    "why", "how", "their", "them", "they", "we", "our", "your", "he",
    "she", "him", "her", "his", "my", "me", "i", "you", "us",
    "program", "funding", "grant", "application", "support", "provide",
    "project", "including", "include", "includes", "new", "development",
}


def clean_text(text: str) -> str:
    """
    Clean and normalize text for NLP processing.

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string.
    """
    if not text or not isinstance(text, str):
        return ""

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Remove special characters, keep alphanumeric and spaces
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    Tokenize text into individual words.

    Args:
        text: Cleaned text string.
        remove_stopwords: Whether to remove stop words.

    Returns:
        List of tokens.
    """
    text = clean_text(text)
    tokens = text.split()

    # Filter short tokens (< 3 chars)
    tokens = [t for t in tokens if len(t) >= 3]

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]

    return tokens


def extract_keywords(text: str, top_n: int = 10) -> list[tuple[str, int]]:
    """
    Extract top keywords from text based on frequency.

    Args:
        text: Input text.
        top_n: Number of top keywords to return.

    Returns:
        List of (keyword, count) tuples.
    """
    tokens = tokenize(text)
    counter = Counter(tokens)
    return counter.most_common(top_n)


def extract_keywords_from_corpus(texts: list[str], top_n: int = 20) -> list[tuple[str, int]]:
    """
    Extract top keywords from a collection of texts.

    Args:
        texts: List of text strings.
        top_n: Number of top keywords to return.

    Returns:
        List of (keyword, count) tuples.
    """
    all_tokens = []
    for text in texts:
        all_tokens.extend(tokenize(text))

    counter = Counter(all_tokens)
    return counter.most_common(top_n)


def compute_text_similarity(text1: str, text2: str) -> float:
    """
    Compute simple Jaccard similarity between two texts.

    Args:
        text1: First text.
        text2: Second text.

    Returns:
        Similarity score between 0 and 1.
    """
    tokens1 = set(tokenize(text1))
    tokens2 = set(tokenize(text2))

    if not tokens1 or not tokens2:
        return 0.0

    intersection = tokens1 & tokens2
    union = tokens1 | tokens2

    return len(intersection) / len(union)
