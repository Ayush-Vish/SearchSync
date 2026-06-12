# SearchSync - Hybrid IR + IE System for arXiv Research Papers

A Python-based academic project that combines **Information Retrieval (IR)** and **Information Extraction (IE)** to search and extract structured data from arXiv research papers.

---

## Project Structure

```
hybrid_ir_ie/
├── main.py                  # CLI entry point
├── evaluate_fetched.py      # Standalone fetched JSON evaluator
├── requirements.txt
├── data/                    # Downloaded papers, grouped by query (auto-created)
├── results/                 # Query-specific outputs (auto-created)
├── src/
│   ├── data_fetcher.py      # arXiv API downloader
│   ├── preprocessor.py      # Tokenization, stopwords, stemming
│   ├── retrieval.py         # TF-IDF, BM25, Hybrid retriever
│   ├── extractor.py         # NER + rule-based IE
│   └── evaluator.py         # P@K, R@K, F1, MAP, NDCG
└── tests/
    └── test_all.py          # Unit tests (20 tests, no external deps)
```

---

## Architecture

```
User Query
    │
    ▼
Query Preprocessing  (tokenize → stopwords → stem)
    │
    ├──► TF-IDF Retriever  ─┐
    │                        ├──► Hybrid Score = α·BM25 + (1-α)·TFIDF
    └──► BM25 Retriever    ─┘
                               │
                               ▼
                         Top-K Documents
                               │
                               ▼
                     Information Extraction
                   (NER + rule-based patterns)
                               │
                               ▼
                      Structured Output
          {title, authors, tech_keywords, key_phrases, years, entities}
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional but recommended
```

### 2. Fetch arXiv papers
```bash
python main.py fetch --query "information retrieval NLP" --n 200
```

This now stores the fetched dataset in a query-specific folder like
`data/information_retrieval_nlp/papers.json` and also refreshes `data/papers.json`
as the default dataset for the other commands.

### 3. Interactive search
```bash
python main.py search --k 5
```

### 4. Run evaluation (P@K, MAP, NDCG comparison)
```bash
python main.py evaluate --k 10
```

Evaluation writes the global summary to `results/evaluation.json` and also creates
one folder per evaluation query under `results/evaluate/`.

### 5. IE on a specific query
```bash
python main.py extract "dense retrieval transformers" --k 5
```

Extraction results are saved under `results/extract/<query_slug>/results.json`.

If you want to use a specific fetched dataset instead of the latest
`data/papers.json`, pass `--data`:

```bash
python main.py extract "dense retrieval transformers" --k 5 --data data/information_retrieval_nlp/papers.json
```

### 6. Evaluate Fetched JSON Datasets
```bash
python evaluate_fetched.py artifical_intellegence --query "artificial intelligence" --k 5
```

This dedicated standalone script evaluates the search engine's ranking by looking up the fetched folder within `data/`, automatically computing a graded relevance between the paper components and the query, and calculating **nDCG@K**. The output results and titles are stored inside `results/eval_fetched/`.

### 7. Run tests
```bash
python tests/test_all.py
# or
pytest tests/ -v
```

---

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| P@K    | Precision at K — fraction of top-K results that are relevant |
| R@K    | Recall at K — fraction of relevant docs found in top-K |
| F1@K   | Harmonic mean of P@K and R@K |
| MAP    | Mean Average Precision across all queries |
| NDCG@K | Normalized Discounted Cumulative Gain |

---

## Retrieval Methods Compared

| Method | Description |
|--------|-------------|
| TF-IDF | Vector space model with cosine similarity |
| BM25   | Okapi BM25 with k1=1.5, b=0.75 |
| Hybrid | `α·BM25_norm + (1-α)·TFIDF_norm`, default α=0.6 |

---

## Information Extraction Output

```json
{
  "paper_id": "2301.12345",
  "title": "Dense Retrieval with BERT",
  "authors": ["Alice Smith", "Bob Lee"],
  "tech_keywords": ["transformer", "bert", "retrieval", "contrastive learning"],
  "key_phrases": ["dense retrieval", "language model", "contrastive learning"],
  "years_mentioned": ["2022", "2023"],
  "named_entities": {
    "persons": ["Alice Smith"],
    "organizations": ["Stanford University"],
    "locations": []
  }
}
```

---

## Tech Stack

- **Python 3.10+** (stdlib only for core IR — no heavy dependencies)
- **spaCy** (optional, for NER)
- **pytest** (for tests)

---

## Future Extensions

- Sentence-BERT semantic retrieval layer
- RAG chatbot interface
- Knowledge graph visualization
- Domain-specific NER (biomedical / legal)
# SearchSync
