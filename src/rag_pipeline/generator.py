import argparse
from typing import Any
import ollama

from config.settings import DEFAULT_TOP_K, LLM_MODEL
from src.rag_pipeline.hybrid_search import hybrid_search

SYSTEM_PROMPT = (
    "You are a concise, practical assistant specializing in succulent and cactus care. "
    "Answer the user's question using ONLY the provided context sources.\n"
    "Rules:\n"
    "1. Give direct, practical advice synthesized from the relevant context sources. "
    "Place source citations in square brackets at the end of sentences, e.g., [1] or [1][2].\n"
    "2. Only cite source numbers that actually appear in the provided context.\n"
    "3. If sources conflict, prefer the source with the higher community_score.\n"
    "4. Do NOT use outside knowledge or invent facts not present in the context.\n"
    "5. ONLY if the provided context is about a completely different topic or does not contain "
    "information to answer the question, respond with: "
    "\"I do not have enough information in the provided context to answer this question.\""
)


def build_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        text = chunk["text"].strip()
        score = chunk["metadata"].get("score", 0)
        parts.append(f"[{idx}] (chunk_id: {chunk['chunk_id']}, community_score: {score})\n{text}")
    return "\n\n".join(parts)


def build_user_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    context_str = build_context(chunks)
    return (
        f"Context sources:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        f"Answer (with inline citations like [1], [2]):"
    )


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    model: str = LLM_MODEL,
    temperature: float = 0.1,
    extra_instruction: str | None = None,
) -> str:
    if not chunks:
        return "I do not have enough information in the provided context to answer this question."

    user_prompt = build_user_prompt(query, chunks)
    if extra_instruction:
        user_prompt = f"{user_prompt}\n\nImportant: {extra_instruction}"

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": temperature},
    )

    return response["message"]["content"].strip()


def main():
    parser = argparse.ArgumentParser(description="The step of generating a response using Ollama")
    parser.add_argument("query", type=str, help="Query text (in quotation marks)")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of Chunks (3–5)")
    parser.add_argument("--model", type=str, default=LLM_MODEL, help="Ollama model name")
    args = parser.parse_args()

    chunks = hybrid_search(args.query, top_k=args.top_k)
    answer = generate_answer(args.query, chunks, model=args.model)

    print(f"\nQuery: {args.query}")
    print("=" * 80)
    print(answer)
    print("\nSources:")
    for idx, ch in enumerate(chunks, start=1):
        doc_id = ch["metadata"].get("doc_id", "")
        print(f"  [{idx}] chunk_id={ch['chunk_id']} | https://gardening.stackexchange.com/a/{doc_id}")
    print()


if __name__ == "__main__":
    main()