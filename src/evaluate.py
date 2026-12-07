import json
import chromadb
import numpy as np
from rich.console import Console
from rich.table import Table
from rich import box
from sentence_transformers import SentenceTransformer

from config.settings import (
    CORPUS_PATH,
    EMBEDDINGS_PATH,
    EVAL_SET_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
    MODEL_NAME,
)


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_temp_collection(
    client, name: str, chunks: list[dict], embeddings: np.ndarray, metadata: dict
):
    collection = client.create_collection(name=name, metadata=metadata)
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            embeddings=embeddings[i : i + batch_size].tolist(),
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "doc_id": str(c["doc_id"]),
                    "chunk_index": int(c["chunk_index"]),
                    "score": int(c["score"]),
                    "type": str(c["type"]),
                }
                for c in batch
            ],
        )
    return collection


def evaluate_config(
    collection,
    eval_set: list[dict],
    query_embeddings: list[list[float]],
    where: dict | None = None,
) -> dict:
    hits_5 = 0
    hits_10 = 0
    details = []

    for item, q_emb in zip(eval_set, query_embeddings):
        expected_id = item["expected_chunk_id"]
        query_kwargs = {
            "query_embeddings": [q_emb],
            "n_results": 10,
            "include": ["metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where

        res = collection.query(**query_kwargs)
        retrieved_ids = res["ids"][0]

        rank = retrieved_ids.index(expected_id) + 1 if expected_id in retrieved_ids else None
        if rank is not None and rank <= 5:
            hits_5 += 1
        if rank is not None and rank <= 10:
            hits_10 += 1

        details.append(
            {
                "query": item["query"],
                "expected_id": expected_id,
                "rank": rank,
                "top1_id": retrieved_ids[0] if retrieved_ids else "-",
            }
        )

    total = len(eval_set)
    return {
        "hits_5": hits_5,
        "hits_10": hits_10,
        "total": total,
        "recall_5": hits_5 / total,
        "recall_10": hits_10 / total,
        "details": details,
    }


def main():
    console = Console()

    chunks = load_jsonl(CORPUS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    eval_set = load_jsonl(EVAL_SET_PATH)

    model = SentenceTransformer(MODEL_NAME)
    queries = [item["query"] for item in eval_set]
    query_embeddings = model.encode(queries, normalize_embeddings=True).tolist()

    persistent_client = chromadb.PersistentClient(path=CHROMA_DIR)
    base_collection = persistent_client.get_collection(name=COLLECTION_NAME)

    # Тимчасова колекція у пам'яті з розширеними параметрами HNSW
    ephemeral_client = chromadb.EphemeralClient()
    tuned_hnsw_col = build_temp_collection(
        ephemeral_client,
        "succulents_hnsw_tuned",
        chunks,
        embeddings,
        {"hnsw:space": "cosine", "hnsw:search_ef": 100, "hnsw:M": 32},
    )

    experiments = [
        ("1. Baseline (cosine, standard HNSW)", base_collection, None),
        ("2. HNSW Settings (cosine, ef_search=100, M=32)", tuned_hnsw_col, None),
        (
            "3. Filters (cosine, type='answer', score>=0)",
            base_collection,
            {"$and": [{"type": "answer"}, {"score": {"$gte": 0}}]},
        ),
    ]

    summary_table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    summary_table.add_column("Search Configuration", style="white")
    summary_table.add_column("Hits@5", justify="center", style="cyan")
    summary_table.add_column("Recall@5", justify="center", style="bold green")
    summary_table.add_column("Hits@10", justify="center", style="cyan")
    summary_table.add_column("Recall@10", justify="center", style="bold green")

    best_name = ""
    best_result = None

    for name, col, where_filter in experiments:
        res = evaluate_config(col, eval_set, query_embeddings, where=where_filter)
        summary_table.add_row(
            name,
            f"{res['hits_5']}/{res['total']}",
            f"{res['recall_5']:.2%}",
            f"{res['hits_10']}/{res['total']}",
            f"{res['recall_10']:.2%}",
        )
        if best_result is None or (res["recall_5"], res["recall_10"]) > (
            best_result["recall_5"],
            best_result["recall_10"],
        ):
            best_name = name
            best_result = res

    console.print()
    console.print(summary_table)

    detail_table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold cyan",
    )
    detail_table.add_column("№", justify="center", width=3)
    detail_table.add_column("Expected", justify="center", style="cyan", width=10)
    detail_table.add_column("Rank", justify="center", width=6)
    detail_table.add_column("Top-1 ID", justify="center", width=10)
    detail_table.add_column("Query text", overflow="fold")

    for idx, d in enumerate(best_result["details"], start=1):
        if d["rank"] is None:
            rank_str = "[bold red]Miss[/bold red]"
        elif d["rank"] <= 5:
            rank_str = f"[bold green]{d['rank']}[/bold green]"
        else:
            rank_str = f"[yellow]{d['rank']}[/yellow]"

        detail_table.add_row(
            str(idx),
            d["expected_id"],
            rank_str,
            d["top1_id"],
            d["query"],
        )

    console.print()
    console.print(detail_table)
    console.print()


if __name__ == "__main__":
    main()