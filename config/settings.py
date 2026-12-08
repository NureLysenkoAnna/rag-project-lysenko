from pathlib import Path

# Корінь проєкту
BASE_DIR = Path(__file__).resolve().parent.parent

# Шляхи до даних
DATA_DIR = BASE_DIR / "data"
CORPUS_PATH = DATA_DIR / "data_corpus.jsonl"
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
CHROMA_DIR = BASE_DIR / "chroma_db"
EVAL_SET_PATH = BASE_DIR / "tests" / "eval-set.jsonl"
OUTPUTS_DIR = BASE_DIR / "outputs"
GOLD_SET_PATH = BASE_DIR / "tests" / "gold-set.jsonl"
GOLD_SET_RESULTS_PATH = OUTPUTS_DIR / "gold_set_eval.json"

# Параметри векторної бази та моделі
COLLECTION_NAME = "succulents"
MODEL_NAME = "all-MiniLM-L6-v2"

# Параметри моделі генерації
LLM_MODEL = "llama3.2:3b"
RRF_K = 60
DEFAULT_TOP_K = 5