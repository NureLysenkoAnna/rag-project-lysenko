import re

from src.rag_pipeline.hybrid_search import hybrid_search
from src.rag_cli import run_rag_pipeline

# Оригінальний запит, перефразування, очікуваний chunk_id
PARAPHRASE_PAIRS = [
    (
        "What DIY watering system can keep my cactus alive while I am away for two months?",
        "How can I build a homemade watering setup for my cactus during a two-month trip?",
        "690_1",
    ),
    (
        "How can I safely hold and repot a cactus with thick, sharp spines without hurting my hands?",
        "What is the safest way to grip and transplant a spiny cactus without getting pricked?",
        "3007_1",
    ),
    (
        "Is it possible to graft a cactus onto a non-cactus succulent rootstock?",
        "Can you successfully graft a cactus scion onto a succulent that is not a cactus?",
        "3067_1",
    ),
    (
        "Can I plant succulents in a glass bowl without drainage holes, and what substrate layers should I use?",
        "Is it possible to grow succulents in a drainless glass container, and what layers go inside?",
        "6012_1",
    ),
    (
        "Does putting a layer of gravel or clay shards at the bottom of a pot actually improve drainage for succulents?",
        "Do rocks or broken terracotta pieces at the bottom of a succulent pot really help with drainage?",
        "7028_1",
    ),
    (
        "Are all store-bought Aloe Vera plants safe to eat in smoothies, or are some varieties toxic?",
        "Can you safely eat any Aloe plant bought from a shop in smoothies, or are certain types poisonous?",
        "24558_1",
    ),
    (
        "Why are the decorative rocks on top of my store-bought succulent pot glued together, and should I remove them?",
        "Why do stores glue pebbles onto succulent soil, and is it better to take them off?",
        "24858_1",
    ),
    (
        "What succulent grows tiny plantlets along its leaf edges, and is it safe around pets and children?",
        "Which succulent produces baby plants on the margins of its leaves, and is it toxic to kids and pets?",
        "30003_1",
    ),
]


def jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


# MR 1: Інваріантність Recall@5 до семантичного перефразування запитів

def test_mr1_recall_invariance_to_paraphrasing() -> None:
    """MR1: Recall@5 ретривера має зберігатися стабільним при перефразуванні запитів."""
    orig_hits = 0
    para_hits = 0
    same_recall_outcome = 0
    jaccards: list[float] = []

    print("\n[MR1] Перефразування запитів (гібридний пошук, top-5):")
    for idx, (q_orig, q_para, expected_id) in enumerate(PARAPHRASE_PAIRS, start=1):
        res_orig = [c["chunk_id"] for c in hybrid_search(q_orig, top_k=5)]
        res_para = [c["chunk_id"] for c in hybrid_search(q_para, top_k=5)]

        hit_orig = expected_id in res_orig
        hit_para = expected_id in res_para
        orig_hits += int(hit_orig)
        para_hits += int(hit_para)
        if hit_orig == hit_para:
            same_recall_outcome += 1

        j = jaccard(set(res_orig), set(res_para))
        jaccards.append(j)
        orig_str = "Знайдено" if hit_orig else "Не знайдено"
        para_str = "Знайдено" if hit_para else "Не знайдено"
        print(
            f"  Пара {idx} (очік. {expected_id}): оригінал={orig_str}, "
            f"перефразування={para_str} | збіг top-5 (Жаккар)={j:.2f}"
        )

    n = len(PARAPHRASE_PAIRS)
    recall_orig = orig_hits / n
    recall_para = para_hits / n
    recall_diff = abs(recall_orig - recall_para)
    invariance_rate = same_recall_outcome / n
    avg_jaccard = sum(jaccards) / n

    print(
        f"[MR1 Підсумок] Recall@5 оригінал={recall_orig:.2%} | "
        f"перефразування={recall_para:.2%} | різниця={recall_diff:.2%} | "
        f"інваріантність={invariance_rate:.2%} | середній Жаккар top-5={avg_jaccard:.4f}"
    )

    assert recall_diff <= 0.25, f"Завелике відхилення Recall@5: {recall_diff:.2%}"
    assert invariance_rate >= 0.75, f"Низька інваріантність результату Recall@5: {invariance_rate:.2%}"


# MR 2: Інваріантність Recall@5 та top-5 до зміни регістру і пунктуації

def test_mr2_case_and_punctuation_invariance() -> None:
    """MR2: Переведення запиту у верхній регістр і видалення пунктуації не повинні погіршувати Recall@5."""
    orig_hits = 0
    pert_hits = 0
    jaccards: list[float] = []

    for q_orig, _, expected_id in PARAPHRASE_PAIRS:
        q_pert = re.sub(r"[^\w\s]", "", q_orig).upper()

        res_orig = [c["chunk_id"] for c in hybrid_search(q_orig, top_k=5)]
        res_pert = [c["chunk_id"] for c in hybrid_search(q_pert, top_k=5)]

        orig_hits += int(expected_id in res_orig)
        pert_hits += int(expected_id in res_pert)
        jaccards.append(jaccard(set(res_orig), set(res_pert)))

    n = len(PARAPHRASE_PAIRS)
    recall_orig = orig_hits / n
    recall_pert = pert_hits / n
    avg_jaccard = sum(jaccards) / n

    print(
        f"\n[MR2 Підсумок] Регістр і пунктуація | Recall@5 оригінал={recall_orig:.2%} "
        f"проти зміненого={recall_pert:.2%} | середній Жаккар top-5={avg_jaccard:.4f}"
    )

    assert abs(recall_orig - recall_pert) <= 0.15, "Recall@5 змінився після зміни регістру/пунктуації"
    assert avg_jaccard >= 0.70, f"Занизький перетин top-5 (Жаккар={avg_jaccard:.4f})"


# MR 3: Перетин множин цитованих чанків між парами перефразованих запитів

def test_mr3_cited_chunks_overlap_on_paraphrases() -> None:
    """MR3: Перефразовані запити мають давати перетин множин реально процитованих чанків."""
    selected_pairs = [
        PARAPHRASE_PAIRS[3],  # скляна ємність без дренажу (6012_1)
        PARAPHRASE_PAIRS[4],  # міф про дренаж із гравію (7028_1)
        PARAPHRASE_PAIRS[7],  # токсичність каланхое (30003_1)
    ]

    non_empty_intersections = 0
    jaccards: list[float] = []

    print("\n[MR3] Перетин процитованих чанків між перефразуваннями (повний RAG):")
    for idx, (q_orig, q_para, expected_id) in enumerate(selected_pairs, start=1):
        out_orig = run_rag_pipeline(q_orig)
        out_para = run_rag_pipeline(q_para)

        assert out_orig["statistics"]["contract_passed"] is True, "Порушено контракт цитування (оригінал)"
        assert out_para["statistics"]["contract_passed"] is True, "Порушено контракт цитування (перефразування)"

        cited_orig = {s["chunk_id"] for s in out_orig["sources"]}
        cited_para = {s["chunk_id"] for s in out_para["sources"]}
        inter = cited_orig & cited_para
        j = jaccard(cited_orig, cited_para)

        if inter:
            non_empty_intersections += 1
        jaccards.append(j)

        print(
            f"  Пара {idx} (очік. {expected_id}): оригінал={sorted(cited_orig)} | "
            f"перефразування={sorted(cited_para)} | спільні={sorted(inter)} | Жаккар={j:.4f}"
        )

    overlap_rate = non_empty_intersections / len(selected_pairs)
    avg_jaccard = sum(jaccards) / len(selected_pairs)

    print(
        f"[MR3 Підсумок] Пар зі спільними цитатами: {non_empty_intersections}/{len(selected_pairs)} "
        f"({overlap_rate:.2%}) | середній Жаккар цитат={avg_jaccard:.4f}"
    )

    assert overlap_rate >= 0.66, "Занадто низький перетин цитованих чанків між перефразуваннями"