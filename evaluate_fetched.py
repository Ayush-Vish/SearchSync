import os
import json
import argparse
import math
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from preprocessor import preprocess


def ndcg(rels):
    """Ultra short code (plug directly)"""
    dcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal = sorted(rels, reverse=True)
    idcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0


def compute_graded_relevance(query: str, paper: dict) -> int:
    """
    Strict graded relevance (0, 1, or 2).

    Rel 2 — Highly Relevant (strong evidence in title AND abstract):
        • ≥2 query tokens match the title, OR
        • ≥1 title match  AND  ≥2 abstract matches

    Rel 1 — Partially Relevant (weak signal):
        • ≥1 title match  AND  ≥1 abstract match  (but not qualifying for Rel 2)
        • OR ≥3 abstract-only matches

    Rel 0 — Not Relevant:
        • Everything else (title-only single match without abstract support,
          or only 1-2 abstract matches with no title match)
    """
    q_tokens = set(preprocess(query))
    title_tokens   = set(preprocess(paper.get('title', '')))
    abstract_tokens = set(preprocess(paper.get('abstract', '')))

    title_matches    = len(q_tokens & title_tokens)
    abstract_matches = len(q_tokens & abstract_tokens)

    # ── Rel 2: strong dual-field evidence ──────────────────────
    if title_matches >= 2:
        return 2
    if title_matches >= 1 and abstract_matches >= 2:
        return 2

    # ── Rel 1: weak / partial evidence ─────────────────────────
    if title_matches >= 1 and abstract_matches >= 1:
        return 1
    if abstract_matches >= 3:
        return 1

    # ── Rel 0: insufficient evidence ───────────────────────────
    return 0


def main():
    parser = argparse.ArgumentParser(description="Evaluate fetched JSON results using NDCG")
    parser.add_argument("folder", help="Name of the folder in data/ (e.g., artifcal_intellgence)")
    parser.add_argument("--query", required=True, help="Original query string used to fetch these papers")
    parser.add_argument("--k", type=int, default=5, help="Top-K to evaluate (nDCG@K)")
    args = parser.parse_args()

    # Automatically handle if the user passes the full path or just the folder name
    target_dir = args.folder
    if not os.path.exists(target_dir):
        target_dir = os.path.join("data", args.folder)
        
    papers_file = os.path.join(target_dir, "papers.json")

    if not os.path.exists(papers_file):
        print(f"Error: JSON file not found at {papers_file}")
        sys.exit(1)

    with open(papers_file, "r", encoding="utf-8") as f:
        papers = json.load(f)

    print(f"Loaded {len(papers)} papers from {papers_file}")

    # Compute array of relevance scores
    rels = []
    for p in papers:
        rel = compute_graded_relevance(args.query, p)
        rels.append(rel)

    # Use only Top-K
    top_k_rels = rels[:args.k]
    top_k_papers = papers[:args.k]
    
    # Evaluate
    score = ndcg(top_k_rels)
    
    print(f"\nTop {args.k} Papers for query '{args.query}':")
    for i, p in enumerate(top_k_papers):
        safe_title = p.get('title', 'Unknown Title').encode('ascii', 'replace').decode('ascii')
        print(f"  [{i+1}] (Rel: {top_k_rels[i]}) {safe_title}")

    print(f"\nRelevance array (Top {args.k}): {top_k_rels}")
    print(f"nDCG@{args.k} Score: {score:.4f}\n")

    # Save output
    basename = os.path.basename(target_dir.rstrip('/\\'))
    if not basename or basename == "data":
        basename = "evaluation"
    
    out_dir = os.path.join("results", "eval_fetched")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{basename}_ndcg.json")

    evaluated_papers = [
        {"rank": i + 1, "title": p.get("title", ""), "relevance": top_k_rels[i]}
        for i, p in enumerate(top_k_papers)
    ]

    out_data = {
        "source_file": papers_file,
        "query": args.query,
        "k": args.k,
        "relevance_array": top_k_rels,
        "ndcg_score": score,
        "top_papers": evaluated_papers
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)

    print(f"Saved evaluation results to: {out_path}")


if __name__ == "__main__":
    main()
