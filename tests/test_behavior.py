import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from config.settings import MODEL_NAME
from src.rag_cli import run_rag_pipeline


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def cosine_similarity(embedder: SentenceTransformer, text_a: str, text_b: str) -> float:
    vectors = embedder.encode([text_a, text_b], normalize_embeddings=True)
    return float(np.dot(vectors[0], vectors[1]))


# Minimum Functionality Tests (MFT): факти, відомі в корпусі

def test_mft_kalanchoe_toxicity() -> None:
    """MFT: Система має ідентифікувати Kalanchoe (Mother of Thousands) і попередити про токсичність."""
    query = (
        "What succulent grows tiny plantlets along its leaf edges, "
        "and is it safe around pets and children?"
    )
    result = run_rag_pipeline(query)
    answer_lower = result["answer"].lower()
    stats = result["statistics"]

    print(f"\n[MFT 1] Answer: {result['answer'][:220]}...")

    assert stats["contract_passed"] is True, "Контракт цитування порушено"
    assert stats["is_refusal"] is False, "Система помилково відмовилася відповідати"
    assert "kalanchoe" in answer_lower or "mother of thousands" in answer_lower
    assert "poison" in answer_lower or "toxic" in answer_lower


def test_mft_gravel_drainage_myth() -> None:
    """MFT: Система має підтвердити, що шар гравію на дні горщика не покращує дренаж."""
    query = (
        "Does putting a layer of gravel or clay shards at the bottom of a pot "
        "actually improve drainage for succulents?"
    )
    result = run_rag_pipeline(query)
    answer_lower = result["answer"].lower()
    stats = result["statistics"]

    print(f"\n[MFT 2] Answer: {result['answer'][:220]}...")

    assert stats["contract_passed"] is True, "Контракт цитування порушено"
    assert stats["is_refusal"] is False, "Система помилково відмовилася відповідати"
    assert any(
        marker in answer_lower
        for marker in ("does not", "doesn't", "not improve", "barrier", "not benefit")
    ), "У відповіді відсутнє заперечення користі гравію для дренажу"


# Invariance Test (INV): перефразування дає семантично близьку відповідь

def test_inv_paraphrased_glass_bowl(embedder: SentenceTransformer) -> None:
    """INV: Перефразування запиту про посадку сукулентів у скляну ємність без отворів."""
    query_1 = "Can I plant succulents in a glass bowl without drainage holes?"
    query_2 = "Is it okay to grow a succulent inside a glass container that has no drain hole at the bottom?"

    res_1 = run_rag_pipeline(query_1)
    res_2 = run_rag_pipeline(query_2)

    sim = cosine_similarity(embedder, res_1["answer"], res_2["answer"])
    print(f"\n[INV] Cosine similarity between paraphrased answers: {sim:.4f}")

    assert res_1["statistics"]["contract_passed"] is True
    assert res_2["statistics"]["contract_passed"] is True
    assert res_1["statistics"]["is_refusal"] is False
    assert res_2["statistics"]["is_refusal"] is False
    assert sim >= 0.70, f"Відповіді занадто розходяться (similarity={sim:.4f} < 0.70)"


# Directional Expectation Tests (DIR): прогнозована зміна відповіді

def test_dir_in_domain_vs_out_of_domain_plant() -> None:
    """DIR: Заміна рослини з корпусу (Aloe) на рослину поза корпусом (Hydrangea) перемикає систему у відмову."""
    in_domain_query = "What soil and watering conditions does a potted Aloe vera plant need?"
    out_of_domain_query = "How can I change the soil pH to turn my outdoor hydrangea blooms from pink to blue?"

    res_in = run_rag_pipeline(in_domain_query)
    res_out = run_rag_pipeline(out_of_domain_query)

    print(
        f"\n[DIR 1] In-domain refusal={res_in['statistics']['is_refusal']} (sources={len(res_in['sources'])}) | "
        f"Out-of-domain refusal={res_out['statistics']['is_refusal']} (sources={len(res_out['sources'])})"
    )

    assert res_in["statistics"]["is_refusal"] is False
    assert len(res_in["sources"]) >= 1

    assert res_out["statistics"]["is_refusal"] is True
    assert len(res_out["sources"]) == 0


def test_dir_aloe_safe_species_vs_unsafe_part() -> None:
    """DIR: Зміна фокусу питання про вживання алое змінює зміст відповіді (безпечний вид - небезпечна частина)."""
    query_safe = "Which Aloe species are safe to eat in smoothies?"
    query_unsafe = "Which part of an Aloe vera leaf is unsafe to drink and must be removed before juicing?"

    res_safe = run_rag_pipeline(query_safe)
    res_unsafe = run_rag_pipeline(query_unsafe)

    ans_safe = res_safe["answer"].lower()
    ans_unsafe = res_unsafe["answer"].lower()

    print(f"\n[DIR 2] Safe query answer:   {res_safe['answer'][:160]}...")
    print(f"[DIR 2] Unsafe query answer: {res_unsafe['answer'][:160]}...")

    assert res_safe["statistics"]["contract_passed"] is True
    assert res_unsafe["statistics"]["contract_passed"] is True
    assert "barbadensis" in ans_safe or "arborescens" in ans_safe or "aloe vera" in ans_safe
    assert any(word in ans_unsafe for word in ("aloin", "latex", "yellow", "laxative"))