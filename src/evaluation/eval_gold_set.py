import json
import time
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console
from rich.table import Table

from config.settings import BASE_DIR, GOLD_SET_PATH, GOLD_SET_RESULTS_PATH
from src.rag_cli import run_rag_pipeline


def load_gold_set(path: Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_query_recall(
    category: str, expected_ids: list[str], retrieved_ids: list[str]
) -> float:
    if not expected_ids:
        return 0.0
    retrieved_set = set(retrieved_ids)
    expected_set = set(expected_ids)
    matched = len(expected_set & retrieved_set)

    if category == "complex":
        return matched / len(expected_set)
    return 1.0 if matched > 0 else 0.0


def evaluate_gold_set(gold_set: list[dict[str, Any]], console: Console) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    total = len(gold_set)
    t_all_start = time.perf_counter()

    for idx, item in enumerate(gold_set, start=1):
        qid = item["id"]
        category = item["category"]
        query = item["query"]
        expected_ids = item["expected_chunk_ids"]
        should_refuse = item["should_refuse"]

        console.print(f"[dim][{idx:02d}/{total}] ({category}) {query[:75]}...[/dim]")

        rag_out = run_rag_pipeline(query)
        stats = rag_out["statistics"]
        retrieved_ids = stats["retrieved_chunks"]
        contract_passed = stats["contract_passed"]
        is_refusal = stats["is_refusal"]

        recall_5 = (
            None
            if should_refuse
            else compute_query_recall(category, expected_ids, retrieved_ids)
        )
        hit_5 = (
            None
            if should_refuse
            else bool(set(expected_ids) & set(retrieved_ids))
        )
        refusal_correct = (is_refusal is True) if should_refuse else None
        false_refusal = (is_refusal is True) if not should_refuse else False

        results.append(
            {
                "id": qid,
                "category": category,
                "query": query,
                "should_refuse": should_refuse,
                "expected_chunk_ids": expected_ids,
                "retrieved_chunks": retrieved_ids,
                "recall_at_5": recall_5,
                "hit_at_5": hit_5,
                "contract_passed": contract_passed,
                "is_refusal": is_refusal,
                "refusal_correct": refusal_correct,
                "false_refusal": false_refusal,
                "attempts": stats["attempts"],
                "validation_reason": stats["validation_reason"],
                "cited_sources": rag_out["sources"],
                "answer": rag_out["answer"],
                "total_time_sec": stats["total_time_sec"],
            }
        )

    elapsed_total = round(time.perf_counter() - t_all_start, 2)

    # Агрегація метрик
    pos_items = [r for r in results if not r["should_refuse"]]
    simple_items = [r for r in results if r["category"] == "simple"]
    complex_items = [r for r in results if r["category"] == "complex"]
    neg_items = [r for r in results if r["should_refuse"]]

    recall_5_all = sum(r["recall_at_5"] for r in pos_items) / len(pos_items)
    recall_5_simple = sum(r["recall_at_5"] for r in simple_items) / len(simple_items)
    recall_5_complex = sum(r["recall_at_5"] for r in complex_items) / len(complex_items)
    hit_5_complex = sum(1 for r in complex_items if r["hit_at_5"]) / len(complex_items)

    valid_citations_all = sum(1 for r in results if r["contract_passed"]) / len(results)
    valid_citations_pos = sum(
        1 for r in pos_items if r["contract_passed"] and not r["is_refusal"]
    ) / len(pos_items)
    false_refusals_count = sum(1 for r in pos_items if r["false_refusal"])

    correct_refusals_count = sum(1 for r in neg_items if r["refusal_correct"])
    correct_refusals_rate = correct_refusals_count / len(neg_items)

    avg_time = sum(r["total_time_sec"] for r in results) / len(results)

    summary = {
        "total_queries": total,
        "positive_queries": len(pos_items),
        "simple_queries": len(simple_items),
        "complex_queries": len(complex_items),
        "negative_queries": len(neg_items),
        "recall_at_5_overall": round(recall_5_all, 4),
        "recall_at_5_simple": round(recall_5_simple, 4),
        "recall_at_5_complex": round(recall_5_complex, 4),
        "hit_at_5_complex": round(hit_5_complex, 4),
        "contract_passed_all_rate": round(valid_citations_all, 4),
        "valid_cited_answers_positive_rate": round(valid_citations_pos, 4),
        "false_refusals_on_positive": false_refusals_count,
        "correct_refusals_count": correct_refusals_count,
        "correct_refusals_rate": round(correct_refusals_rate, 4),
        "avg_latency_sec": round(avg_time, 2),
        "total_eval_time_sec": elapsed_total,
    }

    return {"summary": summary, "details": results}


def print_report(eval_data: dict[str, Any], console: Console) -> None:
    s = eval_data["summary"]
    details = eval_data["details"]

    # Зведена таблиця ключових метрик
    summary_table = Table(
        title=f"Результати оцінювання RAG-системи на еталонному наборі (N = {s['total_queries']})",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    summary_table.add_column("Метрика", style="white")
    summary_table.add_column("Значення", justify="right", style="bold green")
    summary_table.add_column("Примітка", style="cyan")

    summary_table.add_row(
        "Recall@5 (ретривер, усі позитивні)",
        f"{s['recall_at_5_overall']:.2%}",
        f"N = {s['positive_queries']} (simple + complex)",
    )
    summary_table.add_row(
        "  • Recall@5 (simple)",
        f"{s['recall_at_5_simple']:.2%}",
        f"N = {s['simple_queries']}",
    )
    summary_table.add_row(
        "  • Recall@5 (complex, синтез)",
        f"{s['recall_at_5_complex']:.2%}",
        f"Hit@5 (≥1 чанк): {s['hit_at_5_complex']:.2%} (N = {s['complex_queries']})",
    )
    summary_table.add_row(
        "Контракт цитування виконано (усі запити)",
        f"{s['contract_passed_all_rate']:.2%}",
        f"N = {s['total_queries']}",
    )
    summary_table.add_row(
        "Валідні відповіді з цитатами (позитивні)",
        f"{s['valid_cited_answers_positive_rate']:.2%}",
        f"Хибних відмов: {s['false_refusals_on_positive']}/{s['positive_queries']}",
    )
    summary_table.add_row(
        "Коректні відмови (негативні запити)",
        f"{s['correct_refusals_rate']:.2%}",
        f"{s['correct_refusals_count']}/{s['negative_queries']}",
    )
    summary_table.add_row(
        "Середній час обробки 1 запиту",
        f"{s['avg_latency_sec']:.2f} с",
        f"Загальний час: {s['total_eval_time_sec']:.1f} с",
    )

    console.print()
    console.print(summary_table)

    # Таблиця проблемних кейсів
    issues = [
        r
        for r in details
        if (not r["should_refuse"] and (r["recall_at_5"] < 1.0 or not r["contract_passed"] or r["false_refusal"]))
        or (r["should_refuse"] and not r["refusal_correct"])
    ]

    if issues:
        issue_table = Table(
            title=f"Деталізація проблемних запитів ({len(issues)} з {s['total_queries']})",
            box=box.ROUNDED,
            show_lines=True,
            header_style="bold yellow",
        )
        issue_table.add_column("ID", justify="center", width=4)
        issue_table.add_column("Кат.", justify="center", width=8)
        issue_table.add_column("Recall@5", justify="center", width=9)
        issue_table.add_column("Контракт", justify="center", width=9)
        issue_table.add_column("Відмова", justify="center", width=8)
        issue_table.add_column("Expected → Retrieved", overflow="fold")

        for r in issues:
            rec_str = "-" if r["recall_at_5"] is None else f"{r['recall_at_5']:.0%}"
            c_str = "[green]OK[/green]" if r["contract_passed"] else "[red]FAIL[/red]"
            ref_str = "YES" if r["is_refusal"] else "NO"
            chunks_info = f"Exp: {r['expected_chunk_ids']}\nRet: {r['retrieved_chunks']}"
            issue_table.add_row(
                str(r["id"]), r["category"], rec_str, c_str, ref_str, chunks_info
            )

        console.print()
        console.print(issue_table)


def main() -> None:
    console = Console()
    console.print(f"\n[bold cyan]Завантаження еталонного набору даних: {GOLD_SET_PATH}[/bold cyan]")
    gold_set = load_gold_set(GOLD_SET_PATH)

    eval_data = evaluate_gold_set(gold_set, console)

    GOLD_SET_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(GOLD_SET_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_data, f, ensure_ascii=False, indent=2)

    print_report(eval_data, console)
    rel_path = GOLD_SET_RESULTS_PATH.relative_to(BASE_DIR)
    console.print(f"\n[bold green]Детальні результати збережено у: {rel_path}[/bold green]\n")


if __name__ == "__main__":
    main()