"""
preprocessor.py
Text preprocessing: tokenization, stopword removal, stemming/lemmatization.
"""

import re
import string
from typing import Optional


# ── Minimal built-in stopwords (no NLTK download required) ──────────────────
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "not", "no", "nor",
    "so", "yet", "both", "either", "neither", "each", "few", "more", "most",
    "other", "some", "such", "than", "too", "very", "just", "as", "if",
    "then", "that", "this", "these", "those", "it", "its", "we", "our",
    "they", "their", "he", "she", "his", "her", "i", "my", "you", "your",
    "which", "who", "whom", "what", "when", "where", "why", "how", "all",
    "also", "into", "through", "during", "before", "after", "above", "below",
    "between", "out", "up", "down", "about", "while", "paper", "show",
    "present", "propose", "result", "results", "work", "based",
    "used", "use", "new", "method", "approach", "system"
}


def clean_text(text: str) -> str:
    """Lowercase, remove URLs, special chars, and extra whitespace."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # URLs
    # NOTE: digits are kept — they matter for CO2, H2O, 5G, etc.
    text = re.sub(r"[^\w\s]", " ", text)                 # punctuation only
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    """Split cleaned text into tokens."""
    return text.split()


def remove_stopwords(tokens: list[str]) -> list[str]:
    """Filter out stopwords."""
    return [t for t in tokens if t not in STOPWORDS]


def simple_stem(word: str) -> str:
    """
    Very lightweight suffix-stripping stemmer.
    Handles the most common English suffixes without any external library.
    """
    suffixes = ["ational", "tional", "enci", "anci", "izer", "ising",
                "izing", "ation", "ator", "alism", "ness", "ment",
                "ings", "ing", "tion", "ions", "ion", "ies", "ied",
                "ers", "est", "ed", "es", "er", "ly", "al", "ic",
                "ous", "ive", "ful", "s"]
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def stem_tokens(tokens: list[str]) -> list[str]:
    return [simple_stem(t) for t in tokens]


def preprocess(text: str, stem: bool = True) -> list[str]:
    """Full pipeline: clean → tokenize → remove stopwords → stem."""
    tokens = tokenize(clean_text(text))
    tokens = remove_stopwords(tokens)
    if stem:
        tokens = stem_tokens(tokens)
    return tokens


def preprocess_corpus(papers: list[dict], stem: bool = True) -> list[dict]:
    """
    Add token fields to each paper.
    - 'tokens'          : title + abstract combined (used by evaluator / legacy)
    - 'title_tokens'    : title only  (used for title boosting in retrievers)
    - 'abstract_tokens' : abstract only
    """
    for paper in papers:
        title    = paper.get("title", "")
        abstract = paper.get("abstract", "")
        paper["title_tokens"]    = preprocess(title,             stem=stem)
        paper["abstract_tokens"] = preprocess(abstract,          stem=stem)
        paper["tokens"]          = preprocess(title + " " + abstract, stem=stem)
    return papers


if __name__ == "__main__":
    sample = "We propose a novel Transformer-based model for Information Retrieval in 2023."
    print("Original :", sample)
    print("Tokens   :", preprocess(sample))
