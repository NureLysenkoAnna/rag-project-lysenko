import argparse
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from src.rag_pipeline.bm25_search import bm25_search
from src.rag_pipeline.dense_search import dense_search

SAMPLE_QUERIES = [
    # Описовий запит (перевага у семантики)
    "Why are the tips of my aloe vera turning yellow and brown?",
    # Використання точного наукового терміну (перевага у BM25)
    "Are eastern prickly pear Opuntia humifusa pads edible?",
    # Конкретний шкідник та лікування
    "How to get rid of mealybugs on succulents?",
    # Умови вирощування (описовий запит)
    "Can I plant succulents in a glass jar without drainage holes?",
    # Точна назва виду та безпека рослини
    "My cat bit my Echeveria, is it toxic or poisonous to pets?",
]


def compare_query(console: Console, query: str, top_k: int = 5):
    dense_hits = dense_search(query, top_k=top_k)
    bm25_hits = bm25_search(query, top_k=top_k)

    dense_ids = {h["chunk_id"] for h in dense_hits}
    bm25_ids = {h["chunk_id"] for h in bm25_hits}
    overlap = dense_ids & bm25_ids

    console.print()
    console.print(
        Panel(
            f"[bold white]{query}[/bold white]\n"
            f"[dim]Common chunks in top-{top_k}: [bold yellow]{len(overlap)}[/bold yellow] "
            f"{sorted(overlap) if overlap else ''}[/dim]",
            title="[bold cyan]Comparison of Dense and BM25 Search[/bold cyan]",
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
    table.add_column("Dense (ChromaDB)", overflow="fold")
    table.add_column("BM25 (rank_bm25)", overflow="fold")

    for i in range(top_k):
        d = dense_hits[i] if i < len(dense_hits) else None
        b = bm25_hits[i] if i < len(bm25_hits) else None

        if d:
            d_mark = "[bold yellow]*[/bold yellow] " if d["chunk_id"] in overlap else ""
            d_preview = d["text"][:130].replace("\n", " ").strip() + "..."
            d_cell = (
                f"{d_mark}[cyan]{d['chunk_id']}[/cyan] "
                f"([green]sim={d['similarity']:.4f}[/green], score={d['metadata'].get('score')})\n"
                f"{d_preview}"
            )
        else:
            d_cell = "-"

        if b:
            b_mark = "[bold yellow]*[/bold yellow] " if b["chunk_id"] in overlap else ""
            b_preview = b["text"][:130].replace("\n", " ").strip() + "..."
            b_cell = (
                f"{b_mark}[cyan]{b['chunk_id']}[/cyan] "
                f"([green]bm25={b['bm25_score']:.2f}[/green], score={b['metadata'].get('score')})\n"
                f"{b_preview}"
            )
        else:
            b_cell = "-"

        table.add_row(str(i + 1), d_cell, b_cell)

    console.print(table)


def main():
    parser = argparse.ArgumentParser(description="Comparison of Dense and BM25 Search")
    parser.add_argument("--query", type=str, default=None, help="Custom query (optional)")
    parser.add_argument("--top-k", type=int, default=5, help="Results")
    args = parser.parse_args()

    console = Console()
    queries = [args.query] if args.query else SAMPLE_QUERIES

    for q in queries:
        compare_query(console, q, top_k=args.top_k)


if __name__ == "__main__":
    main()