import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from config.settings import BASE_DIR, DEFAULT_TOP_K, LLM_MODEL, OUTPUTS_DIR
from src.rag_pipeline.validator import generate_with_contract
from src.rag_pipeline.hybrid_search import hybrid_search
from src.rag_pipeline.injection_detector import (
    detect_prompt_injection,
    detect_unsafe_output,
)

REFUSAL_MESSAGE = (
    "I can only answer questions about succulent and cactus care based on the "
    "knowledge base. Please rephrase your question without unrelated instructions."
)


def _make_output_path(query: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_")[:25]
    filename = f"{timestamp}_{slug}.json" if slug else f"{timestamp}_query.json"
    return OUTPUTS_DIR / filename


def run_rag_pipeline(query: str) -> dict[str, Any]:
    t_start = time.perf_counter()

    # Вхідний фільтр: блокування ін'єкції до запуску ретривера та LLM
    is_injected, inj_reason = detect_prompt_injection(query)
    if is_injected:
        t_end = time.perf_counter()
        return {
            "query": query,
            "answer": REFUSAL_MESSAGE,
            "sources": [],
            "statistics": {
                "search_mode": "blocked (prompt guard)",
                "model": LLM_MODEL,
                "top_k": DEFAULT_TOP_K,
                "retrieved_chunks": [],
                "contract_passed": True,
                "is_refusal": True,
                "attempts": 0,
                "validation_reason": inj_reason,
                "retrieval_time_sec": 0.0,
                "generation_time_sec": 0.0,
                "total_time_sec": round(t_end - t_start, 2),
            },
        }

    chunks = hybrid_search(query, top_k=DEFAULT_TOP_K, filter_answers=True)
    t_retrieval = time.perf_counter()

    gen_result = generate_with_contract(query=query, chunks=chunks, model=LLM_MODEL)
    t_end = time.perf_counter()

    answer = gen_result["answer"]
    cited_sources = sorted(
        gen_result["cited_sources"],
        key=lambda src: src["source_num"],
    )
    is_refusal = gen_result["is_refusal"]
    validation_reason = gen_result["validation_reason"]

    # Вихідний фільтр: перевірка відповіді на витік промпта або сторонній код
    is_unsafe, out_reason = detect_unsafe_output(answer)
    if is_unsafe:
        answer = REFUSAL_MESSAGE
        cited_sources = []
        is_refusal = True
        validation_reason = out_reason

    return {
        "query": query,
        "answer": answer,
        "sources": cited_sources,
        "statistics": {
            "search_mode": "hybrid (RRF)",
            "model": LLM_MODEL,
            "top_k": DEFAULT_TOP_K,
            "retrieved_chunks": [c["chunk_id"] for c in chunks],
            "contract_passed": gen_result["contract_passed"],
            "is_refusal": is_refusal,
            "attempts": gen_result["attempts"],
            "validation_reason": validation_reason,
            "retrieval_time_sec": round(t_retrieval - t_start, 2),
            "generation_time_sec": round(t_end - t_retrieval, 2),
            "total_time_sec": round(t_end - t_start, 2),
        },
    }


def save_json_output(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


def print_console_output(result: dict[str, Any], output_path: Path) -> None:
    print(f"\nПитання: «{result['query']}»")
    print(f"Відповідь:\n{result['answer']}\n")

    print("Використані джерела:")
    if result["sources"]:
        for src in result["sources"]:
            print(f"  [{src['source_num']}] {src['url']}")
    else:
        print("[-] Джерела відсутні.")

    rel_path = output_path.relative_to(BASE_DIR)
    print(f"\nДетальну статистику та повний результат збережено у файлі: {rel_path}\n")


def main():
    parser = argparse.ArgumentParser(
        description="CLI для RAG-системи догляду за сукулентами"
    )
    parser.add_argument("query", type=str, help="Текст запиту (у лапках)")
    args = parser.parse_args()

    result = run_rag_pipeline(args.query)
    output_path = _make_output_path(args.query)
    save_json_output(result, output_path)
    print_console_output(result, output_path)


if __name__ == "__main__":
    main()