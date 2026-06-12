"""
retrieval.py
Information Retrieval engines: TF-IDF, BM25, and Semantic (sentence-transformers).
All return ranked lists of (paper_index, score) tuples.
"""

import math
import sys, os
from collections import Counter, defaultdict
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))
from preprocessor import preprocess


# ─────────────────────────────────────────────────────────────
# TF-IDF
# ─────────────────────────────────────────────────────────────

class TFIDFRetriever:
    """
    Vector-space TF-IDF retrieval with optional title boosting.
    Scoring: cosine similarity between query TF-IDF vector and doc TF-IDF vectors.
    title_boost: title term counts are multiplied by this factor before weighting.
    """

    def __init__(self, title_boost: float = 3.0):
        self.title_boost = title_boost
        self.index: dict[str, dict[int, float]] = defaultdict(dict)  # term → {doc_id: tf-idf}
        self.doc_norms: dict[int, float] = {}
        self.n_docs = 0

    def build_index(self, corpus: list[dict]) -> None:
        """Build inverted index with TF-IDF weights. Title terms weighted by title_boost."""
        self.n_docs = len(corpus)
        tf_matrix: list[Counter] = []

        for doc in corpus:
            # Combine: abstract tokens + boosted title tokens
            base_tf = Counter(doc["tokens"])
            title_tf = Counter(doc.get("title_tokens", []))
            boosted: Counter = Counter()
            # Add base counts first
            for term, cnt in base_tf.items():
                boosted[term] = cnt
            # Add extra (boost-1) × title count on top
            for term, cnt in title_tf.items():
                boosted[term] = boosted.get(term, 0) + int(cnt * (self.title_boost - 1))
            tf_matrix.append(boosted)

        # Document frequency
        df: Counter = Counter()
        for tf in tf_matrix:
            for term in tf:
                df[term] += 1

        # Build weighted index
        for doc_id, tf in enumerate(tf_matrix):
            doc_len_sq = 0.0
            for term, count in tf.items():
                tf_val = 1 + math.log(count) if count > 0 else 0
                idf_val = math.log((self.n_docs + 1) / (df[term] + 1)) + 1  # smoothed
                weight = tf_val * idf_val
                self.index[term][doc_id] = weight
                doc_len_sq += weight ** 2
            self.doc_norms[doc_id] = math.sqrt(doc_len_sq) if doc_len_sq > 0 else 1.0

        print(f"[TF-IDF] Index built: {len(self.index)} unique terms, {self.n_docs} documents.")

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return top-k (doc_id, score) pairs for the query."""
        q_tokens = preprocess(query)
        q_tf = Counter(q_tokens)

        scores: dict[int, float] = defaultdict(float)
        q_norm = 0.0

        for term, count in q_tf.items():
            if term not in self.index:
                continue
            df = len(self.index[term])
            idf = math.log((self.n_docs + 1) / (df + 1)) + 1
            q_weight = (1 + math.log(count)) * idf
            q_norm += q_weight ** 2
            for doc_id, doc_weight in self.index[term].items():
                scores[doc_id] += q_weight * doc_weight

        q_norm = math.sqrt(q_norm) if q_norm > 0 else 1.0

        # Cosine normalisation
        ranked = sorted(
            [(doc_id, score / (self.doc_norms[doc_id] * q_norm))
             for doc_id, score in scores.items()],
            key=lambda x: -x[1]
        )
        return ranked[:top_k]


# ─────────────────────────────────────────────────────────────
# BM25
# ─────────────────────────────────────────────────────────────

class BM25Retriever:
    """
    Okapi BM25 retrieval with optional title boosting.
    k1, b are standard hyper-parameters.
    title_boost: title term counts are multiplied by this factor.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, title_boost: float = 3.0):
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.index: dict[str, dict[int, int]] = defaultdict(dict)  # term → {doc_id: tf}
        self.doc_lengths: dict[int, int] = {}
        self.avg_dl = 0.0
        self.n_docs = 0

    def build_index(self, corpus: list[dict]) -> None:
        self.n_docs = len(corpus)
        total_len = 0

        for doc_id, doc in enumerate(corpus):
            tokens = doc["tokens"]
            title_tokens = doc.get("title_tokens", [])
            self.doc_lengths[doc_id] = len(tokens)
            total_len += len(tokens)
            # Base term frequencies
            tf = Counter(tokens)
            # Boost title terms
            title_tf = Counter(title_tokens)
            for term, cnt in title_tf.items():
                tf[term] = tf.get(term, 0) + int(cnt * (self.title_boost - 1))
            for term, count in tf.items():
                self.index[term][doc_id] = count

        self.avg_dl = total_len / self.n_docs if self.n_docs else 1.0
        print(f"[BM25]   Index built: {len(self.index)} unique terms, {self.n_docs} documents. Avg doc length: {self.avg_dl:.1f}")

    def _idf(self, term: str) -> float:
        df = len(self.index.get(term, {}))
        return math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        q_tokens = preprocess(query)
        scores: dict[int, float] = defaultdict(float)

        for term in set(q_tokens):
            if term not in self.index:
                continue
            idf = self._idf(term)
            for doc_id, tf in self.index[term].items():
                dl = self.doc_lengths[doc_id]
                norm_tf = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                )
                scores[doc_id] += idf * norm_tf

        ranked = sorted(scores.items(), key=lambda x: -x[1])
        return ranked[:top_k]


# ─────────────────────────────────────────────────────────────
# Semantic Retriever  (requires: pip install sentence-transformers)
# ─────────────────────────────────────────────────────────────

class SemanticRetriever:
    """
    Dense semantic retrieval using sentence-transformers.
    Encodes papers and queries into embedding vectors and ranks
    by cosine similarity — works for ANY natural language query
    without relying on exact keyword overlap.

    Model used: all-MiniLM-L6-v2  (~80 MB, downloads once on first use)
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for SemanticRetriever.\n"
                "Install it with: pip install sentence-transformers"
            )
        print(f"[Semantic] Loading model '{self.MODEL_NAME}' (downloads once ~80 MB)...")
        self._model = SentenceTransformer(self.MODEL_NAME)
        self._embeddings = None   # shape: (n_docs, dim)
        self._corpus_texts: list[str] = []
        self.n_docs = 0

    def build_index(self, corpus: list[dict]) -> None:
        """
        Encode every paper's title + abstract into a dense vector.
        corpus entries must have 'title' and/or 'abstract' keys.
        """
        self.n_docs = len(corpus)
        self._corpus_texts = [
            doc.get("title", "") + " " + doc.get("abstract", "")
            for doc in corpus
        ]
        print(f"[Semantic] Encoding {self.n_docs} documents...")
        self._embeddings = self._model.encode(
            self._corpus_texts,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalise → dot product = cosine sim
        )
        print(f"[Semantic] Index built: {self.n_docs} documents, dim={self._embeddings.shape[1]}.")

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        """Return top-k (doc_id, cosine_similarity) pairs for the query."""
        if self._embeddings is None:
            raise RuntimeError("Call build_index() before search().")
        import numpy as np
        q_emb = self._model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]  # shape: (dim,)
        # cosine similarity = dot product (both are L2-normalised)
        scores = self._embeddings @ q_emb           # shape: (n_docs,)
        top_indices = np.argsort(-scores)[:top_k]   # descending
        return [(int(i), float(scores[i])) for i in top_indices]


# ─────────────────────────────────────────────────────────────
# Hybrid Retriever  (BM25 + TF-IDF  OR  BM25 + TF-IDF + Semantic)
# ─────────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Combines BM25, TF-IDF, and optionally Semantic scores.

    Keyword-only mode (default, no extra deps):
        Final Score = alpha * BM25_norm + (1-alpha) * TFIDF_norm

    Tri-hybrid semantic mode (requires sentence-transformers):
        Final Score = w_bm25 * BM25_norm
                    + w_tfidf * TFIDF_norm
                    + w_sem   * Semantic_norm
        Defaults: w_bm25=0.3, w_tfidf=0.2, w_sem=0.5
    """

    def __init__(
        self,
        alpha: float = 0.6,
        use_semantic: bool = False,
        w_bm25: float = 0.3,
        w_tfidf: float = 0.2,
        w_sem: float = 0.5,
    ):
        self.alpha = alpha
        self.use_semantic = use_semantic
        self.w_bm25 = w_bm25
        self.w_tfidf = w_tfidf
        self.w_sem = w_sem
        self.bm25 = BM25Retriever()
        self.tfidf = TFIDFRetriever()
        self.semantic: Optional[SemanticRetriever] = None
        if use_semantic:
            self.semantic = SemanticRetriever()

    def build_index(self, corpus: list[dict]) -> None:
        self.bm25.build_index(corpus)
        self.tfidf.build_index(corpus)
        if self.semantic is not None:
            self.semantic.build_index(corpus)

    def _normalize(self, results: list[tuple[int, float]]) -> dict[int, float]:
        """Min-max normalize scores to [0, 1]."""
        if not results:
            return {}
        scores = [s for _, s in results]
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return {doc_id: 1.0 for doc_id, _ in results}
        return {doc_id: (s - min_s) / (max_s - min_s) for doc_id, s in results}

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        bm25_results = self.bm25.search(query, top_k=50)
        tfidf_results = self.tfidf.search(query, top_k=50)

        bm25_norm = self._normalize(bm25_results)
        tfidf_norm = self._normalize(tfidf_results)

        if self.semantic is not None:
            # ── Tri-hybrid: BM25 + TF-IDF + Semantic ──────────────────────
            sem_results = self.semantic.search(query, top_k=50)
            sem_norm = self._normalize(sem_results)
            all_docs = set(bm25_norm) | set(tfidf_norm) | set(sem_norm)
            combined = {
                doc_id: self.w_bm25  * bm25_norm.get(doc_id, 0.0)
                        + self.w_tfidf * tfidf_norm.get(doc_id, 0.0)
                        + self.w_sem   * sem_norm.get(doc_id, 0.0)
                for doc_id in all_docs
            }
        else:
            # ── Keyword-only: BM25 + TF-IDF ───────────────────────────────
            all_docs = set(bm25_norm) | set(tfidf_norm)
            combined = {
                doc_id: self.alpha * bm25_norm.get(doc_id, 0.0)
                        + (1 - self.alpha) * tfidf_norm.get(doc_id, 0.0)
                for doc_id in all_docs
            }

        ranked = sorted(combined.items(), key=lambda x: -x[1])
        return ranked[:top_k]


if __name__ == "__main__":
    # Quick smoke-test with dummy data (keyword-only, no external deps needed)
    dummy = [
        {"tokens": ["information", "retrieval", "bm25", "rank"],
         "title": "Information Retrieval", "abstract": "BM25 ranking methods."},
        {"tokens": ["machine", "learn", "neural", "network"],
         "title": "Machine Learning", "abstract": "Neural network models."},
        {"tokens": ["retrieval", "augment", "generat", "language", "model"],
         "title": "RAG", "abstract": "Retrieval augmented generation language model."},
    ]
    r = HybridRetriever()
    r.build_index(dummy)
    print(r.search("information retrieval ranking"))
