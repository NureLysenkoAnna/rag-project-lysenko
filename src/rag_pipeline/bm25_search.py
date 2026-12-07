import argparse
import json
import re
from typing import Any
from rank_bm25 import BM25Okapi

from config.settings import CORPUS_PATH, DEFAULT_TOP_K

_bm25_cache: dict[bool, tuple[BM25Okapi, list[dict[str, Any]]]] = {}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _get_bm25_index(filter_answers: bool) -> tuple[BM25Okapi, list[dict[str, Any]]]:
    if filter_answers in _bm25_cache:
        return _bm25_cache[filter_answers]

    chunks: list[dict[str, Any]] = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if filter_answers and not (
                item.get("type") == "answer" and int(item.get("score", 0)) >= 0
            ):
                continue
            chunks.append(item)

    tokenized_corpus = [_tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    _bm25_cache[filter_answers] = (bm25, chunks)
    return bm25, chunks


def bm25_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filter_answers: bool = True,
) -> list[dict[str, Any]]:
    bm25, chunks = _get_bm25_index(filter_answers)
    tokenized_query = _tokenize(query)

    if not tokenized_query:
        return []

    scores = bm25.get_scores(tokenized_query)
    ranked_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    results = []
    for rank, idx in enumerate(ranked_indices, start=1):
        c = chunks[idx]
        results.append(
            {
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "bm25_score": round(float(scores[idx]), 4),
                "rank": rank,
                "metadata": {
                    "doc_id": str(c["doc_id"]),
                    "chunk_index": int(c["chunk_index"]),
                    "score": int(c["score"]),
                    "type": str(c["type"]),
                },
            }
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Sparse (BM25) search")
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Chunks")
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Search all posts (do not filter)",
    )
    args = parser.parse_args()

    hits = bm25_search(
        args.query,
        top_k=args.top_k,
        filter_answers=not args.all_types,
    )

    print(f"\nBM25 search results for: {args.query}\n")
    for item in hits:
        preview = item["text"][:180].replace("\n", " ")
        print(
            f"[{item['rank']}] id={item['chunk_id']} | bm25={item['bm25_score']} | "
            f"type={item['metadata']['type']} | score={item['metadata']['score']}"
        )
        print(f"    {preview}...\n")


if __name__ == "__main__":
    main()