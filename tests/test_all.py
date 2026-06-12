"""
tests/test_all.py
Unit tests for all major components.
Run: python -m pytest tests/ -v
     (or just: python tests/test_all.py)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import math
import json


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessor tests
# ─────────────────────────────────────────────────────────────────────────────

def test_clean_removes_urls():
    from preprocessor import clean_text
    result = clean_text("Visit https://example.com for more info")
    assert "http" not in result and "example" not in result.split()

def test_clean_lowercases():
    from preprocessor import clean_text
    assert clean_text("HELLO World") == "hello world"

def test_stopword_removal():
    from preprocessor import preprocess
    tokens = preprocess("this is a test of the system", stem=False)
    assert "this" not in tokens
    assert "test" in tokens or "system" in tokens

def test_stem():
    from preprocessor import simple_stem
    assert simple_stem("running") == "runn"        # -ing stripped
    assert simple_stem("organizations") == "organizat"  # -ions stripped

def test_preprocess_pipeline():
    from preprocessor import preprocess
    tokens = preprocess("Information Retrieval using BERT models in 2023")
    assert isinstance(tokens, list)
    assert all(isinstance(t, str) for t in tokens)


# ─────────────────────────────────────────────────────────────────────────────
# Retrieval tests
# ─────────────────────────────────────────────────────────────────────────────

DUMMY_CORPUS = [
    {"tokens": ["inform", "retriev", "search", "document"]},
    {"tokens": ["machin", "learn", "neural", "network", "deep"]},
    {"tokens": ["inform", "extract", "named", "entiti", "recognit"]},
    {"tokens": ["bert", "transform", "languag", "model", "pretrain"]},
    {"tokens": ["retriev", "augment", "generat", "languag", "model"]},
]

def test_tfidf_build_and_search():
    from retrieval import TFIDFRetriever
    r = TFIDFRetriever()
    r.build_index(DUMMY_CORPUS)
    results = r.search("information retrieval", top_k=3)
    assert len(results) <= 3
    assert all(isinstance(doc_id, int) for doc_id, _ in results)
    # Doc 0 ("information retrieval search") should rank highly
    top_ids = [doc_id for doc_id, _ in results]
    assert 0 in top_ids

def test_bm25_build_and_search():
    from retrieval import BM25Retriever
    r = BM25Retriever()
    r.build_index(DUMMY_CORPUS)
    results = r.search("machine learning", top_k=3)
    assert len(results) <= 3
    top_ids = [doc_id for doc_id, _ in results]
    assert 1 in top_ids  # doc 1 is most relevant

def test_hybrid_search():
    from retrieval import HybridRetriever
    r = HybridRetriever(alpha=0.6)
    r.build_index(DUMMY_CORPUS)
    results = r.search("transformer language model", top_k=3)
    assert len(results) <= 3
    scores = [s for _, s in results]
    # scores should be descending
    assert scores == sorted(scores, reverse=True)

def test_hybrid_score_range():
    from retrieval import HybridRetriever
    r = HybridRetriever()
    r.build_index(DUMMY_CORPUS)
    results = r.search("neural network deep learning", top_k=5)
    for _, score in results:
        assert 0.0 <= score <= 1.0 + 1e-9  # allow tiny float error


# ─────────────────────────────────────────────────────────────────────────────
# Semantic Retriever tests
# ─────────────────────────────────────────────────────────────────────────────

DUMMY_CORPUS_WITH_TEXT = [
    {"tokens": ["inform", "retriev", "search", "document"],
     "title": "Information Retrieval", "abstract": "Searching documents using BM25."},
    {"tokens": ["machin", "learn", "neural", "network", "deep"],
     "title": "Deep Learning", "abstract": "Neural network for classification."},
    {"tokens": ["carbon", "emiss", "cnn", "convolut"],
     "title": "Carbon Emission CNN", "abstract": "Reducing CO2 using convolutional neural networks."},
]

def test_semantic_fallback():
    """
    If sentence-transformers is NOT installed, SemanticRetriever should raise
    a clean ImportError with a helpful message.
    """
    import sys, importlib
    # Temporarily hide sentence_transformers to simulate missing install
    orig = sys.modules.get("sentence_transformers", None)
    sys.modules["sentence_transformers"] = None  # type: ignore
    try:
        # Re-import to bypass module-level caching
        import importlib
        import retrieval as _r
        importlib.reload(_r)
        try:
            _r.SemanticRetriever()
            assert False, "Expected ImportError was not raised"
        except ImportError as e:
            assert "sentence-transformers" in str(e).lower() or "pip install" in str(e)
    finally:
        if orig is None:
            sys.modules.pop("sentence_transformers", None)
        else:
            sys.modules["sentence_transformers"] = orig
        importlib.reload(_r)


def test_hybrid_keyword_only_unchanged():
    """
    HybridRetriever without use_semantic=True must behave exactly as before:
    scores in [0,1] and sorted descending.
    """
    from retrieval import HybridRetriever
    r = HybridRetriever(alpha=0.6, use_semantic=False)
    r.build_index(DUMMY_CORPUS_WITH_TEXT)
    results = r.search("carbon emission convolutional", top_k=3)
    assert len(results) >= 1
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)
    for s in scores:
        assert 0.0 <= s <= 1.0 + 1e-9


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator tests
# ─────────────────────────────────────────────────────────────────────────────

def test_precision_at_k():
    from evaluator import precision_at_k
    retrieved = [1, 2, 3, 4, 5]
    relevant = {1, 3, 5}
    assert precision_at_k(retrieved, relevant, 5) == 3 / 5

def test_recall_at_k():
    from evaluator import recall_at_k
    retrieved = [1, 2, 3]
    relevant = {1, 3, 7}
    assert abs(recall_at_k(retrieved, relevant, 3) - 2/3) < 1e-9

def test_f1_at_k():
    from evaluator import f1_at_k
    retrieved = [1, 2, 3, 4, 5]
    relevant = {1, 3, 5}
    p = 3/5
    r = 1.0  # all 3 relevant docs retrieved
    expected = 2 * p * r / (p + r)
    assert abs(f1_at_k(retrieved, relevant, 5) - expected) < 1e-9

def test_average_precision():
    from evaluator import average_precision
    retrieved = [1, 2, 3, 4, 5]
    relevant = {1, 3}
    # hits at positions 1, 3
    # AP = (1/1 + 2/3) / 2 = (1 + 0.667) / 2 = 0.833
    ap = average_precision(retrieved, relevant)
    assert abs(ap - (1.0 + 2/3) / 2) < 1e-6

def test_map():
    from evaluator import mean_average_precision
    results = {
        "q1": [1, 2, 3],
        "q2": [4, 5, 6],
    }
    relevance = {
        "q1": {1, 3},
        "q2": {4},
    }
    # AP q1: hits at 1,3 → (1 + 2/3)/2 ≈ 0.833
    # AP q2: hit at 4   → 1/1 / 1 = 1.0
    # MAP ≈ (0.833 + 1.0)/2 ≈ 0.917
    map_val = mean_average_precision(results, relevance)
    assert abs(map_val - ((1 + 2/3)/2 + 1.0) / 2) < 1e-6

def test_ndcg_at_k():
    from evaluator import ndcg_at_k
    retrieved = [1, 2, 3, 4, 5]
    relevant = {1, 3}
    ndcg = ndcg_at_k(retrieved, relevant, 5)
    assert 0.0 <= ndcg <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Extractor tests
# ─────────────────────────────────────────────────────────────────────────────

DUMMY_PAPER = {
    "id": "2301.12345",
    "title": "BERT for Dense Retrieval in NLP",
    "abstract": (
        "We present a new transformer-based model for dense retrieval. "
        "The system uses contrastive learning and outperforms BM25. "
        "Experiments done at Stanford University in 2022 show strong results."
    ),
    "authors": ["Alice Smith", "Bob Lee"],
    "published": "2023-01-01T00:00:00Z",
    "categories": ["cs.IR", "cs.CL"],
    "url": "https://arxiv.org/abs/2301.12345"
}

def test_extract_basic_fields():
    from extractor import extract_from_paper
    result = extract_from_paper(DUMMY_PAPER)
    assert result["paper_id"] == "2301.12345"
    assert result["title"] == DUMMY_PAPER["title"]
    assert isinstance(result["authors"], list)

def test_extract_years():
    from extractor import extract_from_paper
    paper = dict(DUMMY_PAPER)
    paper["abstract"] = "Experiments done at Stanford University in 2022 show strong results."
    result = extract_from_paper(paper)
    assert "2022" in result.get("years_mentioned", [])

def test_extract_tech_keywords():
    from extractor import extract_from_paper
    result = extract_from_paper(DUMMY_PAPER)
    assert len(result.get("tech_keywords", [])) > 0

def test_extract_key_phrases():
    from extractor import extract_from_paper
    result = extract_from_paper(DUMMY_PAPER)
    assert isinstance(result.get("key_phrases", []), list)

def test_ie_precision_recall():
    from evaluator import ie_precision_recall_f1
    extracted = ["BERT", "Stanford", "2022"]
    gt = ["bert", "stanford", "transformer"]
    p, r, f1 = ie_precision_recall_f1(extracted, gt)
    assert 0 <= p <= 1 and 0 <= r <= 1 and 0 <= f1 <= 1


# ─────────────────────────────────────────────────────────────────────────────
# Runner (for running without pytest)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_clean_removes_urls,
        test_clean_lowercases,
        test_stopword_removal,
        test_stem,
        test_preprocess_pipeline,
        test_tfidf_build_and_search,
        test_bm25_build_and_search,
        test_hybrid_search,
        test_hybrid_score_range,
        test_semantic_fallback,
        test_hybrid_keyword_only_unchanged,
        test_precision_at_k,
        test_recall_at_k,
        test_f1_at_k,
        test_average_precision,
        test_map,
        test_ndcg_at_k,
        test_extract_basic_fields,
        test_extract_years,
        test_extract_tech_keywords,
        test_extract_key_phrases,
        test_ie_precision_recall,
    ]

    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}  →  {e}")
            failed += 1

    print(f"\n{passed}/{passed+failed} tests passed.")
    if failed:
        sys.exit(1)
