import argparse
import chromadb
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from sentence_transformers import SentenceTransformer

from config.settings import (
    CHROMA_DIR,
    COLLECTION_NAME,
    MODEL_NAME,
)


def search(query: str, top_k: int = 5):
    console = Console()

    model = SentenceTransformer(MODEL_NAME)
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_collection(name=COLLECTION_NAME)

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    console.print()
    console.print(
        Panel(
            f"[bold white]{query}[/bold white]",
            title="[bold cyan]Search query[/bold cyan]",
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
    table.add_column("Similarity", justify="right", width=10)
    table.add_column("Type", justify="center", width=10)
    table.add_column("Score", justify="center", width=5)
    table.add_column("Text excerpt", overflow="fold")

    for rank, (chunk_id, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        similarity = 1.0 - dist
        doc_type = str(meta.get("type", ""))
        type_styled = (
            f"[green]{doc_type}[/green]"
            if doc_type == "answer"
            else f"[yellow]{doc_type}[/yellow]"
        )
        score = str(meta.get("score", 0))
        preview = doc[:180].strip() + ("..." if len(doc) > 180 else "")

        table.add_row(
            str(rank),
            chunk_id,
            f"{similarity:.4f}",
            type_styled,
            score,
            preview,
        )

    console.print(table)
    console.print()


def main():
    parser = argparse.ArgumentParser(
        description="Semantic search of a data corpus on succulent care"
    )
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument(
        "--top-k", type=int, default=5, help="Number of results (default: 5)"
    )
    args = parser.parse_args()

    search(args.query, top_k=args.top_k)


if __name__ == "__main__":
    main()