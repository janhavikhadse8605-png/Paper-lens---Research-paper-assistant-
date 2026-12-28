"""Free, local embeddings via fastembed (ONNX, CPU-only, no API key).
The model (~70 MB) is downloaded from Hugging Face once and cached."""
import threading

import numpy as np

from . import config

_embedder = None
_lock = threading.Lock()


class FastEmbedder:
    def __init__(self, model_name=config.EMBED_MODEL):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name)

    def embed_documents(self, texts):
        return _normalize(np.array(list(self.model.embed(texts)), dtype=np.float32))

    def embed_query(self, text):
        return _normalize(np.array(list(self.model.query_embed([text])), dtype=np.float32))[0]


def _normalize(m):
    m = np.atleast_2d(m)
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


def get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            _embedder = FastEmbedder()
        return _embedder


def set_embedder(e):
    """Used by tests to inject a deterministic fake embedder."""
    global _embedder
    _embedder = e
