import json
import os
import time
import chromadb
import numpy as np

from config.settings import (
    CORPUS_PATH,
    EMBEDDINGS_PATH,
    CHROMA_DIR,
    COLLECTION_NAME,
)

BATCH_SIZE = 500


def get_dir_size_mb(path: str) -> float:
    total_bytes = 0
    for dirpath, _, filenames in os.walk(path):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)
            if os.path.isfile(filepath):
                total_bytes += os.path.getsize(filepath)
    return total_bytes / (1024 * 1024)


def load_corpus(jsonl_path: str) -> list[dict]:
    chunks = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            chunks.append(json.loads(line))
    return chunks


def build_index():
    chunks = load_corpus(CORPUS_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)

    assert len(chunks) == embeddings.shape[0], (
        f"Невідповідність кількості: чанків {len(chunks)}, векторів {embeddings.shape[0]}"
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    existing_collections = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing_collections:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    start_time = time.time()

    for i in range(0, len(chunks), BATCH_SIZE):
        batch_chunks = chunks[i : i + BATCH_SIZE]
        batch_embeddings = embeddings[i : i + BATCH_SIZE].tolist()

        ids = [c["chunk_id"] for c in batch_chunks]
        documents = [c["text"] for c in batch_chunks]
        metadatas = [
            {
                "doc_id": str(c["doc_id"]),
                "chunk_index": int(c["chunk_index"]),
                "score": int(c["score"]),
                "type": str(c["type"]),
            }
            for c in batch_chunks
        ]

        collection.add(
            ids=ids,
            embeddings=batch_embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    index_time = time.time() - start_time
    disk_size_mb = get_dir_size_mb(CHROMA_DIR)

    print(f"Сховище: ChromaDB (локальний шлях: {CHROMA_DIR}/)")
    print(f"Кількість векторів в індексі: {collection.count()}")
    print(f"Розмірність вектора: {embeddings.shape[1]}")
    print(f"Час індексації: {index_time:.2f} с")
    print(f"Розмір індексу на диску: {disk_size_mb:.2f} МБ")


if __name__ == "__main__":
    build_index()