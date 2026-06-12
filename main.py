"""
main.py — ResearchGenie
End-to-end CLI for arXiv Hybrid IR + IE.

Usage:
    python main.py fetch       -- download arXiv papers
    python main.py search      -- interactive search loop
    python main.py evaluate    -- run benchmark evaluation
    python main.py extract     -- run IE on top results for a query
    python main.py pipeline    -- full end-to-end: fetch→index→search→extract→evaluate
"""

import sys
import os
import json
import argparse
import re

# Ensure src/ is in path when running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_fetcher import fetch_arxiv_papers, load_papers
from preprocessor import preprocess_corpus
from retrieval import TFIDFRetriever, BM25Retriever, HybridRetriever, SemanticRetriever
from extractor import extract_from_paper
from evaluator import (
    compare_retrievers,
    precision_at_k,
    recall_at_k,
    f1_at_k,
    average_precision,
    ndcg_at_k,
)


# ─────────────────────────────────────────────────────────────
# ANSI Color Helpers  (no external deps)
# ─────────────────────────────────────────────────────────────
import os as _os
_NO_COLOR = not _os.isatty(1)   # disable colors when piped to a file

def _c(code: str, text: str) -> str:
    return text if _NO_COLOR else f"\033[{code}m{text}\033[0m"

def cyan(t):    return _c("96",   t)
def green(t):   return _c("92",   t)
def yellow(t):  return _c("93",   t)
def red(t):     return _c("91",   t)
def magenta(t): return _c("95",   t)
def blue(t):    return _c("94",   t)
def bold(t):    return _c("1",    t)
def dim(t):     return _c("2",    t)
def white(t):   return _c("97",   t)


RESEARCHGENIE_BANNER = f"""
{magenta(bold('  ██████╗ ███████╗███████╗███████╗ █████╗ ██████╗  ██████╗██╗  ██╗'))}
{magenta(bold('  ██╔══██╗██╔════╝██╔════╝██╔════╝██╔══██╗██╔══██╗██╔════╝██║  ██║'))}
{cyan(bold('  ██████╔╝█████╗  ███████╗█████╗  ███████║██████╔╝██║     ███████║'))}
{cyan(bold('  ██╔══██╗██╔══╝  ╚════██║██╔══╝  ██╔══██║██╔══██╗██║     ██╔══██║'))}
{blue(bold('  ██║  ██║███████╗███████║███████╗██║  ██║██║  ██║╚██████╗██║  ██║'))}
{blue(bold('  ╚═╝  ╚═╝╚══════╝╚══════╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝'))}
{magenta(bold('   ██████╗ ███████╗███╗   ██╗██╗███████╗'))}
{magenta(bold('  ██╔════╝ ██╔════╝████╗  ██║██║██╔════╝'))}
{cyan(bold('  ██║  ███╗█████╗  ██╔██╗ ██║██║█████╗  '))}
{cyan(bold('  ██║   ██║██╔══╝  ██║╚██╗██║██║██╔══╝  '))}
{blue(bold('  ╚██████╔╝███████╗██║ ╚████║██║███████╗'))}
{blue(bold('   ╚═════╝ ╚══════╝╚═╝  ╚═══╝╚═╝╚══════╝'))}
  {dim('Hybrid Information Retrieval + Extraction · arXiv Edition')}
"""


DATA_PATH = "data/papers.json"
DATA_ROOT = "data"
RESULTS_ROOT = "results"


def slugify_query(query: str) -> str:
    """Convert a query into a filesystem-friendly folder name."""
    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")
    return slug or "query"


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def save_json(path: str, payload) -> None:
    ensure_parent_dir(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def query_data_path(query: str) -> str:
    return os.path.join(DATA_ROOT, slugify_query(query), "papers.json")


def query_results_dir(command: str, query: str) -> str:
    return os.path.join(RESULTS_ROOT, command, slugify_query(query))


def cmd_fetch(args):
    query_save_path = query_data_path(args.query)
    papers = fetch_arxiv_papers(
        query=args.query,
        max_results=args.n,
        save_path=query_save_path
    )

    # Keep a convenient default dataset path for the rest of the CLI.
    if papers:
        save_json(DATA_PATH, papers)
        print(f"[+] Updated latest dataset at {DATA_PATH}")


def cmd_search(args):
    papers = load_papers(args.data)
    papers = preprocess_corpus(papers)

    if args.semantic:
        print("[*] Semantic mode ON  — using tri-hybrid BM25 + TF-IDF + Sentence-BERT")
        retriever = HybridRetriever(use_semantic=True)
    else:
        retriever = HybridRetriever(alpha=0.6)
    retriever.build_index(papers)

    mode_label = "Semantic Tri-Hybrid" if args.semantic else "Keyword Hybrid"
    print(f"\n=== Hybrid IR System (arXiv) [{mode_label}] ===")
    print("Type your query (or 'quit' to exit)\n")

    while True:
        query = input("Query > ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        results = retriever.search(query, top_k=args.k)
        print(f"\nTop {len(results)} results:\n")
        for rank, (doc_id, score) in enumerate(results, start=1):
            p = papers[doc_id]
            authors_str = ", ".join(p["authors"][:3])
            if len(p["authors"]) > 3:
                authors_str += " et al."
            print(f"  [{rank}] Score: {score:.4f}")
            print(f"       Title   : {p['title']}")
            print(f"       Authors : {authors_str}")
            print(f"       Published: {p['published'][:10]}")
            print(f"       URL     : {p['url']}")
            print()

        # Optional IE on top result
        if results:
            top_doc = papers[results[0][0]]
            ie_result = extract_from_paper(top_doc)
            print("--- Information Extraction (top result) ---")
            print(f"  Tech keywords : {ie_result.get('tech_keywords', [])}")
            print(f"  Key phrases   : {ie_result.get('key_phrases', [])}")
            print(f"  Years         : {ie_result.get('years_mentioned', [])}")
            if ie_result.get("named_entities"):
                ne = ie_result["named_entities"]
                print(f"  Persons       : {ne.get('persons', [])[:5]}")
                print(f"  Organizations : {ne.get('organizations', [])[:5]}")
            print()


def cmd_evaluate(args):
    """
    Evaluation mode: builds a pseudo-relevance set using keyword overlap,
    then compares TF-IDF, BM25, Hybrid, and optionally Semantic retrievers.
    """
    papers = load_papers(args.data)
    papers = preprocess_corpus(papers)

    # Build retrievers
    tfidf = TFIDFRetriever()
    bm25 = BM25Retriever()
    hybrid = HybridRetriever(alpha=0.6)
    tfidf.build_index(papers)
    bm25.build_index(papers)
    hybrid.build_index(papers)

    # Evaluation queries
    eval_queries = [
        "transformer attention mechanism",
        "dense retrieval question answering",
        "named entity recognition biomedical",
        "knowledge graph embedding",
        "text summarization abstractive",
        "contrastive learning representations",
        "document classification BERT",
        "semantic search embeddings",
        "dialogue systems response generation",
        "relation extraction information"
    ]

    # Build pseudo-relevance ground truth:
    # A doc is relevant to a query if it shares >= 2 preprocessed query tokens.
    from preprocessor import preprocess
    relevance = {}
    for q in eval_queries:
        q_tokens = set(preprocess(q))
        rel = set()
        for doc_id, doc in enumerate(papers):
            doc_tokens = set(doc["tokens"])
            if len(q_tokens & doc_tokens) >= 2:
                rel.add(doc_id)
        relevance[q] = rel

    print(f"\nEvaluating on {len(eval_queries)} queries, {len(papers)} documents, top-{args.k}...")

    retrievers = {"TF-IDF": tfidf, "BM25": bm25, "Hybrid (alpha=0.6)": hybrid}
    if args.semantic:
        print("[*] Semantic mode ON — also benchmarking SemanticRetriever and Tri-Hybrid")
        sem = SemanticRetriever()
        sem.build_index(papers)
        tri = HybridRetriever(use_semantic=True)
        tri.build_index(papers)
        retrievers["Semantic"] = sem
        retrievers["Tri-Hybrid (semantic)"] = tri
    summary = compare_retrievers(
        retrievers=retrievers,
        queries=eval_queries,
        relevance=relevance,
        k=args.k,
        verbose=True
    )

    summary_path = os.path.join(RESULTS_ROOT, "evaluation.json")
    save_json(summary_path, summary)
    print(f"[+] Summary saved to {summary_path}")

    for query in eval_queries:
        rel = relevance.get(query, set())
        query_dir = query_results_dir("evaluate", query)
        per_query = {
            "query": query,
            "top_k": args.k,
            "relevant_doc_ids": sorted(rel),
            "retrievers": {},
        }

        for name, retriever in retrievers.items():
            ranked_with_scores = retriever.search(query, top_k=args.k)
            ranked = [doc_id for doc_id, _ in ranked_with_scores]
            per_query["retrievers"][name] = {
                "metrics": {
                    f"P@{args.k}": round(precision_at_k(ranked, rel, args.k), 4),
                    f"R@{args.k}": round(recall_at_k(ranked, rel, args.k), 4),
                    f"F1@{args.k}": round(f1_at_k(ranked, rel, args.k), 4),
                    "AP": round(average_precision(ranked, rel), 4),
                    f"NDCG@{args.k}": round(ndcg_at_k(ranked, rel, args.k), 4),
                },
                "results": [
                    {
                        "rank": rank,
                        "doc_id": doc_id,
                        "score": round(score, 6),
                        "paper_id": papers[doc_id]["id"],
                        "title": papers[doc_id]["title"],
                    }
                    for rank, (doc_id, score) in enumerate(ranked_with_scores, start=1)
                ],
            }

        out_path = os.path.join(query_dir, "results.json")
        save_json(out_path, per_query)
        print(f"[+] Saved per-query evaluation to {out_path}")


def cmd_extract(args):
    """Run IE on top-K results for a given query and print structured output."""
    papers = load_papers(args.data)
    papers = preprocess_corpus(papers)

    if args.semantic:
        print("[*] Semantic mode ON  — using tri-hybrid BM25 + TF-IDF + Sentence-BERT")
        retriever = HybridRetriever(use_semantic=True)
    else:
        retriever = HybridRetriever(alpha=0.6)
    retriever.build_index(papers)

    results = retriever.search(args.query, top_k=args.k)
    extracted_results = []
    print(f"\nIE Results for query: '{args.query}'\n{'='*60}")
    for rank, (doc_id, score) in enumerate(results, start=1):
        ie = extract_from_paper(papers[doc_id])
        extracted_results.append({
            "rank": rank,
            "doc_id": doc_id,
            "score": round(score, 6),
            "extraction": ie,
        })
        print(f"\n[{rank}] {ie['title']}")
        print(f"     Score     : {score:.4f}")
        print(f"     Authors   : {', '.join(ie['authors'][:3])}")
        print(f"     Tech KWs  : {ie['tech_keywords'][:6]}")
        print(f"     Key phrases: {ie['key_phrases']}")
        print(f"     Years     : {ie['years_mentioned']}")

    out_path = os.path.join(query_results_dir("extract", args.query), "results.json")
    save_json(out_path, {
        "query": args.query,
        "top_k": args.k,
        "results": extracted_results,
    })
    print(f"\n[+] Saved extraction results to {out_path}")


def _stage_header(n: str, title: str, emoji: str = "") -> None:
    bar = cyan("━" * 62)
    print(f"\n{bar}")
    print(f"  {cyan(bold(n))}  {white(bold(title))} {emoji}")
    print(f"{bar}")


def _rel_badge(rel: int) -> str:
    """Color-coded relevance badge."""
    if rel == 2:
        return green(bold(f"[Rel:{rel} ★★]"))
    elif rel == 1:
        return yellow(bold(f"[Rel:{rel} ★☆]"))
    else:
        return red(dim(f"[Rel:{rel} ✗ ]"))


def cmd_pipeline(args):
    """Run an end-to-end pipeline: Fetch -> Index -> Search -> Extract -> Evaluate."""
    print(RESEARCHGENIE_BANNER)

    # ── Stage 1: Fetch ──────────────────────────────────────────
    _stage_header("1/4", "FETCHING PAPERS from arXiv", "🌐")
    print(f"  {dim('Topic   :')} {yellow(args.fetch_query)}")
    print(f"  {dim('Count   :')} {yellow(str(args.n))} papers\n")

    query_save_path = query_data_path(args.fetch_query)
    papers = fetch_arxiv_papers(args.fetch_query, args.n, query_save_path)
    if papers:
        save_json(DATA_PATH, papers)
        print(green(f"  ✔  Fetched {len(papers)} papers → {DATA_PATH}"))
    else:
        print(red("  ✘  Fetch failed — using existing dataset."))
        papers = load_papers(DATA_PATH)

    # ── Stage 2: Preprocess & Index ─────────────────────────────
    _stage_header("2/4", "PREPROCESSING & INDEXING", "⚙️ ")
    papers = preprocess_corpus(papers)
    mode_label = "Tri-Hybrid  (BM25 + TF-IDF + Sentence-BERT)" if args.semantic else "Keyword Hybrid  (BM25 + TF-IDF,  α=0.6)"
    print(f"  {dim('Mode    :')} {cyan(mode_label)}")
    if args.semantic:
        retriever = HybridRetriever(use_semantic=True)
    else:
        retriever = HybridRetriever(alpha=0.6)
    retriever.build_index(papers)
    print(green(f"  ✔  Index ready — {len(papers)} documents"))

    # ── Stage 3: Search & Extract ───────────────────────────────
    _stage_header("3/4", f"SEARCH & EXTRACT  (Top {args.k})", "🔍")
    print(f"  {dim('Query   :')} {yellow(args.search_query)}\n")
    results = retriever.search(args.search_query, top_k=args.k)

    for rank, (doc_id, score) in enumerate(results, start=1):
        p = papers[doc_id]
        ie = extract_from_paper(p)
        score_color = green if score >= 0.75 else (yellow if score >= 0.5 else red)
        print(f"  {cyan(bold(f'[{rank}]'))} {score_color(f'Score: {score:.4f}')}  {white(bold(ie['title']))}")
        authors = ", ".join(ie['authors'][:3])
        if len(ie['authors']) > 3:
            authors += " et al."
        print(f"       {dim('Authors  :')} {authors}")
        print(f"       {dim('Tech KWs :')} {magenta(str(ie.get('tech_keywords', [])[:5]))}")
        orgs = ie.get('named_entities', {}).get('organizations', [])[:3]
        print(f"       {dim('Orgs NER :')} {blue(str(orgs))}")
        print()

    # ── Stage 4: Evaluation ──────────────────────────────────────
    _stage_header("4/4", "EVALUATION  (Graded nDCG)", "📊")
    import evaluate_fetched

    rels = []
    print(f"  {dim('Graded Relevance of Top Results:')}\n")
    for rank, (doc_id, _) in enumerate(results, start=1):
        p = papers[doc_id]
        rel = evaluate_fetched.compute_graded_relevance(args.search_query, p)
        rels.append(rel)
        safe_title = p.get('title', 'Unknown Title').encode('ascii', 'replace').decode('ascii')
        print(f"    {cyan(f'[{rank}]')}  {_rel_badge(rel)}  {safe_title}")

    score = evaluate_fetched.ndcg(rels)
    print(f"\n  {dim('Relevance array :')} {yellow(str(rels))}")

    ndcg_color = green if score >= 0.85 else (yellow if score >= 0.6 else red)
    print(f"  {bold('nDCG@' + str(args.k) + ' Score   :')} {ndcg_color(bold(f'{score:.4f}'))}")

    # Grade label
    if score == 1.0:
        grade = green(bold("Perfect ranking! 🏆"))
    elif score >= 0.85:
        grade = green(bold("Excellent 🎯"))
    elif score >= 0.6:
        grade = yellow(bold("Good — room to improve 🔧"))
    else:
        grade = red(bold("Poor — consider tuning retriever ⚠️"))
    print(f"  {dim('Verdict         :')} {grade}")

    out_path = os.path.join(query_results_dir("pipeline", args.search_query), "results.json")
    save_json(out_path, {
        "fetch_query": args.fetch_query,
        "search_query": args.search_query,
        "k": args.k,
        "ndcg": score,
        "relevances": rels,
        "results": [{"title": papers[doc_id]["title"], "score": float(sc), "rel": rel}
                    for (doc_id, sc), rel in zip(results, rels)]
    })
    bar = cyan("━" * 62)
    print(f"\n{bar}")
    print(f"  {green(bold('✔  Pipeline complete!'))}  {dim(f'Saved → {out_path}')}") 
    print(f"{bar}\n")


def main():
    parser = argparse.ArgumentParser(
        description="ResearchGenie — Hybrid IR + IE System for arXiv Research Papers"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # fetch
    p_fetch = sub.add_parser("fetch", help="Download arXiv papers")
    p_fetch.add_argument("--query", default="information retrieval natural language processing", type=str)
    p_fetch.add_argument("--n", default=200, type=int, help="Number of papers to fetch")

    # search
    p_search = sub.add_parser("search", help="Interactive search")
    p_search.add_argument("--k", default=5, type=int, help="Top-K results to show")
    p_search.add_argument("--data", default=DATA_PATH, type=str, help="Path to papers JSON")
    p_search.add_argument("--semantic", action="store_true",
                          help="Enable semantic (sentence-transformer) retrieval")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run benchmark evaluation")
    p_eval.add_argument("--k", default=10, type=int, help="Top-K for metrics")
    p_eval.add_argument("--data", default=DATA_PATH, type=str, help="Path to papers JSON")
    p_eval.add_argument("--semantic", action="store_true",
                        help="Also benchmark SemanticRetriever and Tri-Hybrid")

    # extract
    p_extract = sub.add_parser("extract", help="IE on search results")
    p_extract.add_argument("query", type=str, help="Query string")
    p_extract.add_argument("--k", default=5, type=int)
    p_extract.add_argument("--data", default=DATA_PATH, type=str, help="Path to papers JSON")
    p_extract.add_argument("--semantic", action="store_true",
                           help="Enable semantic retrieval")

    # pipeline
    p_pipeline = sub.add_parser("pipeline", help="Run full end-to-end pipeline (fetch -> index -> search -> extract -> evaluate)")
    p_pipeline.add_argument("--fetch_query", default="information retrieval natural language processing", type=str, help="Topic to download from arXiv")
    p_pipeline.add_argument("--n", default=200, type=int, help="Number of papers to fetch")
    p_pipeline.add_argument("--search_query", required=True, type=str, help="Detailed query to search and evaluate")
    p_pipeline.add_argument("--k", default=5, type=int, help="Top-K results to extract and evaluate")
    p_pipeline.add_argument("--semantic", action="store_true", help="Enable semantic (sentence-transformer) retrieval")

    args = parser.parse_args()

    dispatch = {
        "fetch": cmd_fetch,
        "search": cmd_search,
        "evaluate": cmd_evaluate,
        "extract": cmd_extract,
        "pipeline": cmd_pipeline,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
