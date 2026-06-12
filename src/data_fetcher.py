"""
data_fetcher.py
Fetches research papers from arXiv using their public API.
"""

import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import json
import os
import time


ARXIV_API = "http://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom"}


def fetch_arxiv_papers(query: str, max_results: int = 100, save_path: str = "data/papers.json") -> list[dict]:
    """
    Fetch papers from arXiv and save as JSON.

    Args:
        query: Search query (e.g. 'information retrieval')
        max_results: Number of papers to fetch
        save_path: Where to save the JSON file

    Returns:
        List of paper dicts with id, title, abstract, authors, categories, published
    """
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance",
        "sortOrder": "descending"
    })

    url = f"{ARXIV_API}?{params}"
    print(f"[*] Fetching {max_results} papers for query: '{query}'")

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            xml_data = response.read().decode("utf-8")
    except Exception as e:
        print(f"[!] Failed to fetch from arXiv: {e}")
        return []

    root = ET.fromstring(xml_data)
    papers = []

    for entry in root.findall("atom:entry", NS):
        paper_id_full = entry.find("atom:id", NS).text.strip()
        paper_id = paper_id_full.split("/abs/")[-1]

        title_el = entry.find("atom:title", NS)
        title = title_el.text.strip().replace("\n", " ") if title_el is not None else ""

        summary_el = entry.find("atom:summary", NS)
        abstract = summary_el.text.strip().replace("\n", " ") if summary_el is not None else ""

        authors = [
            a.find("atom:name", NS).text.strip()
            for a in entry.findall("atom:author", NS)
            if a.find("atom:name", NS) is not None
        ]

        categories = [
            c.attrib.get("term", "")
            for c in entry.findall("{http://arxiv.org/schemas/atom}primary_category", NS)
        ]
        # Also grab secondary categories
        for c in entry.findall("{http://www.w3.org/2005/Atom}category"):
            term = c.attrib.get("term", "")
            if term and term not in categories:
                categories.append(term)

        published_el = entry.find("atom:published", NS)
        published = published_el.text.strip() if published_el is not None else ""

        papers.append({
            "id": paper_id,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "categories": categories,
            "published": published,
            "url": paper_id_full
        })

    print(f"[+] Fetched {len(papers)} papers.")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=2)
    print(f"[+] Saved to {save_path}")

    return papers


def load_papers(path: str = "data/papers.json") -> list[dict]:
    """Load papers from a saved JSON file."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"No dataset found at {path}. Run fetch_arxiv_papers() first.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    papers = fetch_arxiv_papers(
        query="information retrieval natural language processing",
        max_results=200,
        save_path="data/papers.json"
    )
    print(f"\nSample paper:\n  Title: {papers[0]['title']}\n  Authors: {papers[0]['authors'][:3]}")
