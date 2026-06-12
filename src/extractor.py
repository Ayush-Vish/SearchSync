"""
extractor.py
Information Extraction: Named Entity Recognition + rule-based field extraction.
Uses spaCy if available, falls back to a regex-based extractor.
"""

import re
import sys, os
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))

# ── Try to import spaCy ──────────────────────────────────────────────────────
try:
    import spacy
    _NLP = None  # lazy-loaded

    def _get_nlp():
        global _NLP
        if _NLP is None:
            try:
                _NLP = spacy.load("en_core_web_sm")
            except OSError:
                print("[!] spaCy model 'en_core_web_sm' not found.")
                print("    Run: python -m spacy download en_core_web_sm")
                _NLP = None
        return _NLP

    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    def _get_nlp():
        return None


# ── Regex patterns ───────────────────────────────────────────────────────────
YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}")
ARXIV_ID_RE = re.compile(r"\b\d{4}\.\d{4,5}(v\d+)?\b")

# Simple university/lab heuristics
ORG_KEYWORDS = ["university", "institute", "lab", "laboratory", "department",
                "college", "school", "center", "centre", "research", "mit",
                "stanford", "cmu", "google", "microsoft", "deepmind", "meta",
                "openai", "amazon", "facebook", "apple", "nvidia"]

TECH_KEYWORDS = [
    "transformer", "bert", "gpt", "llm", "lstm", "cnn", "rnn", "attention",
    "embedding", "neural", "deep learning", "reinforcement", "generative",
    "diffusion", "retrieval", "bm25", "tfidf", "tf-idf", "encoder", "decoder",
    "fine-tuning", "zero-shot", "few-shot", "rag", "vector", "knowledge graph",
    "language model", "named entity", "information extraction"
]


def _spacy_extract(text: str) -> dict:
    """Use spaCy NER to extract entities."""
    nlp = _get_nlp()
    if nlp is None:
        return {}

    doc = nlp(text[:100_000])  # cap at 100k chars
    entities: dict[str, list[str]] = {
        "persons": [], "organizations": [], "locations": [],
        "dates": [], "misc": []
    }

    for ent in doc.ents:
        label = ent.label_
        val = ent.text.strip()
        if not val:
            continue
        if label == "PERSON":
            entities["persons"].append(val)
        elif label in ("ORG", "FAC", "PRODUCT"):
            entities["organizations"].append(val)
        elif label in ("GPE", "LOC"):
            entities["locations"].append(val)
        elif label in ("DATE", "TIME"):
            entities["dates"].append(val)
        else:
            entities["misc"].append(val)

    # Deduplicate
    return {k: list(dict.fromkeys(v)) for k, v in entities.items()}


def _regex_extract(text: str) -> dict:
    """Fallback regex-based extraction."""
    years = list(dict.fromkeys(YEAR_RE.findall(text)))
    emails = list(dict.fromkeys(EMAIL_RE.findall(text)))

    lower = text.lower()
    orgs = [kw for kw in ORG_KEYWORDS if kw in lower]
    techs = [kw for kw in TECH_KEYWORDS if kw in lower]

    return {
        "years": years,
        "emails": emails,
        "org_keywords_found": orgs,
        "tech_keywords_found": techs,
    }


def extract_from_paper(paper: dict) -> dict:
    """
    Full IE pipeline for a single arXiv paper.
    Returns a structured dict with extracted fields.
    """
    title = paper.get("title", "")
    abstract = paper.get("abstract", "")
    full_text = title + " " + abstract

    result = {
        "paper_id": paper.get("id", ""),
        "title": title,
        "authors": paper.get("authors", []),
        "published": paper.get("published", ""),
        "categories": paper.get("categories", []),
        "url": paper.get("url", ""),
    }

    # ── spaCy NER ──
    if SPACY_AVAILABLE and _get_nlp() is not None:
        ner = _spacy_extract(full_text)
        result["named_entities"] = ner
    else:
        result["named_entities"] = {}

    # ── Rule-based ──
    rb = _regex_extract(full_text)
    result["years_mentioned"] = rb.get("years", [])
    result["emails"] = rb.get("emails", [])
    result["tech_keywords"] = rb.get("tech_keywords_found", [])

    # ── Key phrases (top frequent non-stopword bigrams from abstract) ──
    result["key_phrases"] = _extract_keyphrases(abstract, top_n=5)

    return result


def _extract_keyphrases(text: str, top_n: int = 5) -> list[str]:
    """Extract top bigrams from text as key phrases (lightweight)."""
    from preprocessor import preprocess
    tokens = preprocess(text, stem=False)
    bigrams = [f"{tokens[i]} {tokens[i+1]}" for i in range(len(tokens) - 1)]
    from collections import Counter
    counts = Counter(bigrams)
    return [bg for bg, _ in counts.most_common(top_n)]


def extract_corpus(papers: list[dict]) -> list[dict]:
    """Run IE on all papers. Returns list of extraction results."""
    print(f"[IE] Extracting from {len(papers)} papers...")
    results = [extract_from_paper(p) for p in papers]
    print("[IE] Done.")
    return results


if __name__ == "__main__":
    dummy_paper = {
        "id": "2301.00001",
        "title": "Dense Retrieval with BERT for Open-Domain Question Answering",
        "abstract": (
            "We present a dense passage retrieval (DPR) system built on BERT embeddings. "
            "Our method outperforms BM25 on Natural Questions and TriviaQA benchmarks. "
            "The model was trained at Stanford University in 2022 using contrastive learning."
        ),
        "authors": ["Alice Smith", "Bob Lee"],
        "published": "2023-01-15T12:00:00Z",
        "categories": ["cs.IR", "cs.CL"],
        "url": "https://arxiv.org/abs/2301.00001"
    }

    result = extract_from_paper(dummy_paper)
    import json
    print(json.dumps(result, indent=2))
