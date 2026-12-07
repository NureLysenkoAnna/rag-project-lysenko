import argparse
from typing import Any
import chromadb
from sentence_transformers import SentenceTransformer

from config.settings import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    MODEL_NAME,
)

_model = None
_collection = None


def _get_resources():
    global _model, _collection
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    if _collection is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = client.get_collection(name=COLLECTION_NAME)
    return _model, _collection


def dense_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    filter_answers: bool = True,
) -> list[dict[str, Any]]:
    model, collection = _get_resources()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()

    where_filter = None
    if filter_answers:
        where_filter = {
            "$and": [
                {"type": {"$eq": "answer"}},
                {"score": {"$gte": 0}},
            ]
        }

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (chunk_id, text, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": text,
                "similarity": round(1.0 - dist, 4),
                "rank": rank,
                "metadata": meta,
            }
        )

    return chunks


def main():
    parser = argparse.ArgumentParser(description="Dense (vector) search")
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Chunks")
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Search all posts (do not filter)",
    )
    args = parser.parse_args()

    hits = dense_search(
        args.query,
        top_k=args.top_k,
        filter_answers=not args.all_types,
    )

    print(f"\nDense search results for: {args.query}\n")
    for item in hits:
        preview = item["text"][:180].replace("\n", " ")
        print(
            f"[{item['rank']}] id={item['chunk_id']} | sim={item['similarity']} | "
            f"type={item['metadata'].get('type')} | score={item['metadata'].get('score')}"
        )
        print(f"    {preview}...\n")


if __name__ == "__main__":
    main()