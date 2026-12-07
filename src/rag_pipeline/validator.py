import argparse
import re
from typing import Any

from config.settings import DEFAULT_TOP_K, LLM_MODEL
from src.rag_pipeline.generator import generate_answer
from src.rag_pipeline.hybrid_search import hybrid_search

REFUSAL_PHRASES = (
    "do not have enough information",
    "don't have enough information",
    "not enough information",
    "does not contain enough information",
    "does not contain information",
    "cannot answer this question",
)

UNCERTAINTY_NOTICE = (
    "\n\n[Warning: The generated answer did not pass citation validation. "
    "Treat this response with caution and verify against the retrieved sources.]"
)


def extract_citations(text: str) -> list[int]:
    matches = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    cited: list[int] = []
    for group in matches:
        for num_str in group.split(","):
            num = int(num_str.strip())
            if num not in cited:
                cited.append(num)
    return cited


def is_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def validate_citations(answer: str, num_chunks: int) -> dict[str, Any]:
    refusal = is_refusal(answer)
    cited = extract_citations(answer)

    valid = [n for n in cited if 1 <= n <= num_chunks]
    invalid = [n for n in cited if n < 1 or n > num_chunks]

    if invalid:
        return {
            "is_valid": False,
            "is_refusal": refusal,
            "cited_indices": cited,
            "valid_citations": valid,
            "invalid_citations": invalid,
            "reason": f"Cited non-existent source indices: {invalid} (allowed: 1..{num_chunks}).",
        }

    if refusal:
        return {
            "is_valid": True,
            "is_refusal": True,
            "cited_indices": [],
            "valid_citations": [],
            "invalid_citations": [],
            "reason": "Valid refusal due to insufficient context.",
        }

    if not valid:
        return {
            "is_valid": False,
            "is_refusal": False,
            "cited_indices": [],
            "valid_citations": [],
            "invalid_citations": [],
            "reason": "Answer contains no inline source citations.",
        }

    return {
        "is_valid": True,
        "is_refusal": False,
        "cited_indices": cited,
        "valid_citations": valid,
        "invalid_citations": [],
        "reason": "Citation contract satisfied.",
    }


def generate_with_contract(
    query: str,
    chunks: list[dict[str, Any]],
    model: str = LLM_MODEL,
    max_retries: int = 1,
) -> dict[str, Any]:
    num_chunks = len(chunks)
    extra_instruction: str | None = None
    attempts = 0
    answer = ""
    validation: dict[str, Any] = {}

    while attempts <= max_retries:
        attempts += 1
        answer = generate_answer(
            query=query,
            chunks=chunks,
            model=model,
            extra_instruction=extra_instruction,
        )
        validation = validate_citations(answer, num_chunks)

        if validation["is_valid"]:
            break

        # Формування конкретної підказки для повторної спроби
        if validation["invalid_citations"]:
            extra_instruction = (
                f"Your previous answer cited invalid source numbers {validation['invalid_citations']}. "
                f"Only source numbers from 1 to {num_chunks} exist. "
                f"Rewrite the answer citing ONLY valid numbers between [1] and [{num_chunks}]."
            )
        else:
            extra_instruction = (
                f"Your previous answer had no citations. "
                f"You MUST include inline citations like [1] or [2] (between 1 and {num_chunks}) "
                f"for every factual claim, or refuse if the context is insufficient."
            )

    if not validation["is_valid"]:
        answer = answer + UNCERTAINTY_NOTICE

    # Повернення лише реально процитованих валідних джерел (для відмови - порожній список)
    cited_sources = []
    if not validation["is_refusal"]:
        for idx in validation["valid_citations"]:
            ch = chunks[idx - 1]
            doc_id = ch["metadata"].get("doc_id", "")
            cited_sources.append(
                {
                    "source_num": idx,
                    "chunk_id": ch["chunk_id"],
                    "doc_id": doc_id,
                    "score": ch["metadata"].get("score", 0),
                    "url": f"https://gardening.stackexchange.com/a/{doc_id}",
                }
            )

    return {
        "query": query,
        "answer": answer,
        "contract_passed": validation["is_valid"],
        "is_refusal": validation["is_refusal"],
        "attempts": attempts,
        "validation_reason": validation["reason"],
        "cited_sources": cited_sources,
        "retrieved_chunks_count": num_chunks,
    }


def main():
    parser = argparse.ArgumentParser(description="Citation Contract Check")
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Chunks (3–5)")
    parser.add_argument("--model", type=str, default=LLM_MODEL, help="Ollama model name")
    args = parser.parse_args()

    chunks = hybrid_search(args.query, top_k=args.top_k)
    result = generate_with_contract(args.query, chunks, model=args.model)

    print(f"\nЗапит: {result['query']}")
    print("-" * 80)
    print(f"Відповідь: {result['answer']}")
    print("\nПеревірка контракту цитувань:")
    print(f"Контракт дотримано         : {result['contract_passed']}")
    print(f"Чи є відмова               : {result['is_refusal']}")
    print(f"Кількість спроб перевірки  : {result['attempts']}")
    print(f"Деталі перевірки           : {result['validation_reason']}")

    if result["cited_sources"]:
        print("\nВикористані джерела:")
        for src in result["cited_sources"]:
            print(f"  [{src['source_num']}] chunk_id={src['chunk_id']} | {src['url']}")
    else:
        print("\nВикористані джерела: джерела відсутні.")
    print()


if __name__ == "__main__":
    main()