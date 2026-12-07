import argparse
from typing import Any
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config.settings import DEFAULT_TOP_K, RRF_K
from src.rag_pipeline.bm25_search import bm25_search
from src.rag_pipeline.dense_search import dense_search


def hybrid_search(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    rrf_k: int = RRF_K,
    filter_answers: bool = True,
) -> list[dict[str, Any]]:
    candidate_k = max(top_k * 4, 20)

    dense_hits = dense_search(query, top_k=candidate_k, filter_answers=filter_answers)
    bm25_hits = bm25_search(query, top_k=candidate_k, filter_answers=filter_answers)

    fused: dict[str, dict[str, Any]] = {}

    for item in dense_hits:
        cid = item["chunk_id"]
        fused[cid] = {
            "chunk_id": cid,
            "text": item["text"],
            "metadata": item["metadata"],
            "rrf_score": 1.0 / (rrf_k + item["rank"]),
            "dense_rank": item["rank"],
            "bm25_rank": None,
        }

    for item in bm25_hits:
        cid = item["chunk_id"]
        rrf_add = 1.0 / (rrf_k + item["rank"])
        if cid in fused:
            fused[cid]["rrf_score"] += rrf_add
            fused[cid]["bm25_rank"] = item["rank"]
        else:
            fused[cid] = {
                "chunk_id": cid,
                "text": item["text"],
                "metadata": item["metadata"],
                "rrf_score": rrf_add,
                "dense_rank": None,
                "bm25_rank": item["rank"],
            }

    ranked = sorted(
        fused.values(),
        key=lambda x: (x["rrf_score"], x["metadata"].get("score", 0)),
        reverse=True,
    )[:top_k]

    results = []
    for rank, item in enumerate(ranked, start=1):
        results.append(
            {
                "chunk_id": item["chunk_id"],
                "text": item["text"],
                "rrf_score": round(item["rrf_score"], 6),
                "rank": rank,
                "dense_rank": item["dense_rank"],
                "bm25_rank": item["bm25_rank"],
                "metadata": item["metadata"],
            }
        )

    return results


def main():
    parser = argparse.ArgumentParser(description="Hybrid Search (RRF)")
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Chunks")
    parser.add_argument("--rrf-k", type=int, default=RRF_K, help="The k for RRF (default: 60)")
    parser.add_argument(
        "--all-types",
        action="store_true",
        help="Search all posts (do not filter)",
    )
    args = parser.parse_args()

    hits = hybrid_search(
        args.query,
        top_k=args.top_k,
        rrf_k=args.rrf_k,
        filter_answers=not args.all_types,
    )

    console = Console()
    console.print()
    console.print(
        Panel(
            f"[bold white]{args.query}[/bold white]",
            title=f"[bold cyan]Hybrid Search (RRF, k={args.rrf_k})[/bold cyan]",
            border_style="cyan",
            expand=False,
        )
    )

    table = Table(
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
        border_style="bright_black",
    )
    table.add_column("№", justify="center", style="bold", width=3)
    table.add_column("Chunk ID", justify="center", style="cyan", width=10)
    table.add_column("RRF Score", justify="right", style="bold green", width=10)
    table.add_column("Dense", justify="center", width=6)
    table.add_column("BM25", justify="center", width=6)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Text excerpt", overflow="fold")

    for item in hits:
        d_rank = str(item["dense_rank"]) if item["dense_rank"] is not None else "-"
        b_rank = str(item["bm25_rank"]) if item["bm25_rank"] is not None else "-"
        preview = item["text"][:160].replace("\n", " ").strip() + "..."

        table.add_row(
            str(item["rank"]),
            item["chunk_id"],
            f"{item['rrf_score']:.6f}",
            d_rank,
            b_rank,
            str(item["metadata"].get("score", 0)),
            preview,
        )

    console.print(table)
    console.print()


if __name__ == "__main__":
    main()