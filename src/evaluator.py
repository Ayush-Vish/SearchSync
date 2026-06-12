"""
evaluator.py
Evaluation metrics for IR (Precision, Recall, F1, MAP, NDCG)
and IE (entity extraction accuracy).

Ground truth must be provided as a dict: {query: set_of_relevant_doc_ids}
"""

import math
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# IR Metrics
# ─────────────────────────────────────────────────────────────────────────────

def precision_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """P@K: fraction of top-K results that are relevant."""
    top_k = retrieved[:k]
    hits = sum(1 for doc in top_k if doc in relevant)
    return hits / k if k > 0 else 0.0


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """R@K: fraction of relevant docs found in top-K."""
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = sum(1 for doc in top_k if doc in relevant)
    return hits / len(relevant)


def f1_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    p = precision_at_k(retrieved, relevant, k)
    r = recall_at_k(retrieved, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def average_precision(retrieved: list[int], relevant: set[int]) -> float:
    """
    Average Precision (AP) for a single query.
    AP = (1/|R|) * sum_k [ P@k * rel(k) ]
    """
    if not relevant:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / i
    return precision_sum / len(relevant)


def mean_average_precision(results: dict[str, list[int]], relevance: dict[str, set[int]]) -> float:
    """
    MAP over multiple queries.
    results:   {query: [ranked doc ids]}
    relevance: {query: {relevant doc ids}}
    """
    aps = []
    for query, ranked in results.items():
        rel = relevance.get(query, set())
        aps.append(average_precision(ranked, rel))
    return sum(aps) / len(aps) if aps else 0.0


def dcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    dcg = 0.0
    for i, doc_id in enumerate(retrieved[:k], start=1):
        rel = 1 if doc_id in relevant else 0
        dcg += rel / math.log2(i + 1)
    return dcg


def ndcg_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Normalized DCG at K."""
    ideal = sorted([1] * min(len(relevant), k) + [0] * max(0, k - len(relevant)), reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))
    if idcg == 0:
        return 0.0
    return dcg_at_k(retrieved, relevant, k) / idcg


def ndcg(rels):
    """Minimal nDCG for scored relevance array."""
    dcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(rels))
    ideal = sorted(rels, reverse=True)
    idcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0


# ─────────────────────────────────────────────────────────────────────────────
# Comparison utility
# ─────────────────────────────────────────────────────────────────────────────

def compare_retrievers(
    retrievers: dict,           # {"BM25": bm25_obj, "TF-IDF": tfidf_obj, ...}
    queries: list[str],
    relevance: dict[str, set[int]],
    k: int = 10,
    verbose: bool = True
) -> dict[str, dict[str, float]]:
    """
    Run all retrievers on all queries and compute metrics.
    Returns: { retriever_name: { metric: value } }
    """
    summary = {}

    for name, retriever in retrievers.items():
        p_list, r_list, f1_list, ap_list, ndcg_list = [], [], [], [], []

        for query in queries:
            ranked_with_scores = retriever.search(query, top_k=k)
            ranked = [doc_id for doc_id, _ in ranked_with_scores]
            rel = relevance.get(query, set())

            p_list.append(precision_at_k(ranked, rel, k))
            r_list.append(recall_at_k(ranked, rel, k))
            f1_list.append(f1_at_k(ranked, rel, k))
            ap_list.append(average_precision(ranked, rel))
            ndcg_list.append(ndcg_at_k(ranked, rel, k))

        n = len(queries)
        summary[name] = {
            f"P@{k}":  round(sum(p_list) / n, 4),
            f"R@{k}":  round(sum(r_list) / n, 4),
            f"F1@{k}": round(sum(f1_list) / n, 4),
            "MAP":     round(sum(ap_list) / n, 4),
            f"NDCG@{k}": round(sum(ndcg_list) / n, 4),
        }

    if verbose:
        _print_table(summary, k)

    return summary


def _print_table(summary: dict, k: int):
    """Pretty-print a comparison table to stdout."""
    metrics = [f"P@{k}", f"R@{k}", f"F1@{k}", "MAP", f"NDCG@{k}"]
    col_w = 12
    header = f"{'Retriever':<18}" + "".join(f"{m:>{col_w}}" for m in metrics)
    sep = "-" * len(header)

    print("\n" + sep)
    print("  RETRIEVAL EVALUATION RESULTS")
    print(sep)
    print(header)
    print(sep)
    for name, scores in summary.items():
        row = f"{name:<18}" + "".join(f"{scores[m]:>{col_w}.4f}" for m in metrics)
        print(row)
    print(sep + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# IE Metrics
# ─────────────────────────────────────────────────────────────────────────────

def ie_precision_recall_f1(
    extracted: list[str],
    ground_truth: list[str]
) -> tuple[float, float, float]:
    """Entity-level P/R/F1 for a single document."""
    extracted_set = set(e.lower().strip() for e in extracted)
    gt_set = set(g.lower().strip() for g in ground_truth)

    tp = len(extracted_set & gt_set)
    p = tp / len(extracted_set) if extracted_set else 0.0
    r = tp / len(gt_set) if gt_set else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


if __name__ == "__main__":
    # Quick sanity check
    retrieved = [1, 3, 5, 2, 8, 7, 4, 6, 9, 10]
    relevant = {1, 3, 7, 9}

    print(f"P@10    = {precision_at_k(retrieved, relevant, 10):.4f}")
    print(f"R@10    = {recall_at_k(retrieved, relevant, 10):.4f}")
    print(f"F1@10   = {f1_at_k(retrieved, relevant, 10):.4f}")
    print(f"AP      = {average_precision(retrieved, relevant):.4f}")
    print(f"NDCG@10 = {ndcg_at_k(retrieved, relevant, 10):.4f}")
