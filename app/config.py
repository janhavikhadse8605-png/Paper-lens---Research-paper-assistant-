"""Central configuration. Everything is read from environment variables so no
secret ever lives in source code."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("PAPERLENS_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "paperlens.db"

MAX_PAPERS_PER_WORKSPACE = int(os.getenv("PAPERLENS_MAX_PAPERS", "10"))
MAX_UPLOAD_MB = int(os.getenv("PAPERLENS_MAX_UPLOAD_MB", "50"))


# Chunking
CHUNK_TARGET_CHARS = 700
CHUNK_MAX_CHARS = 1100

# Retrieval
TOP_K = 6
# Below this cosine similarity the best passage is treated as "not relevant".
# bge-small scores unrelated text around 0.45-0.55, so 0.6 is a conservative
# floor. Tune it with eval/run_eval.py rather than by feel.
MIN_RELEVANCE = float(os.getenv("PAPERLENS_MIN_RELEVANCE", "0.6"))
# Sentence-vs-cited-passage similarity needed to call a citation "supported".
SUPPORT_THRESHOLD = float(os.getenv("PAPERLENS_SUPPORT_THRESHOLD", "0.7"))

EMBED_MODEL = os.getenv("PAPERLENS_EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# LLM provider: "ollama" (free, local), "openai" (any OpenAI-compatible API,
# e.g. Groq's free tier), or "none" (extractive mode, no generation at all).
LLM_PROVIDER = os.getenv("PAPERLENS_LLM", "ollama").lower()
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "llama-3.1-8b-instant")
LLM_TIMEOUT = float(os.getenv("PAPERLENS_LLM_TIMEOUT", "180"))
