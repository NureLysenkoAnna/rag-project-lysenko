import json
import os
import time
import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import (
    CORPUS_PATH,
    EMBEDDINGS_PATH,
    MODEL_NAME,
)

BATCH_SIZE = 64


def load_corpus_texts(jsonl_path: str) -> list[str]:
    texts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            chunk = json.loads(line)
            texts.append(chunk["text"])
    return texts


def generate_embeddings():
    texts = load_corpus_texts(CORPUS_PATH)
    print(f"Зчитано чанків: {len(texts)}")

    start_load = time.time()
    model = SentenceTransformer(MODEL_NAME)
    print(f"Модель завантажено за {time.time() - start_load:.2f} с")

    start_encode = time.time()
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # L2-нормалізація для косинусної подібності
    )
    encode_time = time.time() - start_encode

    np.save(EMBEDDINGS_PATH, embeddings)
    file_size_mb = os.path.getsize(EMBEDDINGS_PATH) / (1024 * 1024)

    print(f"Модель: {MODEL_NAME}")
    print(f"Кількість векторів: {embeddings.shape[0]}")
    print(f"Розмірність вектора: {embeddings.shape[1]}")
    print(f"Тип даних: {embeddings.dtype}")
    print(f"Час кодування: {encode_time:.2f} с")
    print(f"Збережено у {EMBEDDINGS_PATH} ({file_size_mb:.2f} МБ)")


if __name__ == "__main__":
    generate_embeddings()