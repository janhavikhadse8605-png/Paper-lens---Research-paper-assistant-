"""Tests run fully offline: a hashing embedder replaces the real model and
the LLM is monkeypatched, so behaviour is deterministic and free."""
import os
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

TMP = tempfile.mkdtemp(prefix="paperlens-test-")
os.environ["PAPERLENS_DATA_DIR"] = TMP
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, db, embeddings, retrieval  # noqa: E402
from scripts.make_sample_papers import main as make_papers  # noqa: E402

SAMPLES = Path(TMP) / "samples"
make_papers(SAMPLES)


class HashEmbedder:
    """Bag-of-words hashing vectors: similar wording => high cosine."""
    dim = 512

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for t in retrieval.tokenize(text):
            v[zlib.crc32(t.encode()) % self.dim] += 1
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_documents(self, texts):
        return np.stack([self._vec(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    db.connect(Path(TMP) / f"test-{os.urandom(4).hex()}.db")
    embeddings.set_embedder(HashEmbedder())
    # Hash vectors give lower cosine than a real model; scale thresholds to match.
    monkeypatch.setattr(config, "MIN_RELEVANCE", 0.2)
    monkeypatch.setattr(config, "SUPPORT_THRESHOLD", 0.45)
    yield


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from app import main

    class SyncThread:  # run PDF processing inline so tests need no polling
        def __init__(self, target, args=(), daemon=None):
            self.target, self.args = target, args

        def start(self):
            self.target(*self.args)

    monkeypatch.setattr(main.threading, "Thread", SyncThread)
    with TestClient(main.app) as c:
        yield c


def upload(client, wid, *names):
    files = [("files", (n, (SAMPLES / n).read_bytes(), "application/pdf")) for n in names]
    r = client.post(f"/api/workspaces/{wid}/papers", files=files)
    assert r.status_code == 200, r.text
    return [p["id"] for p in r.json()["papers"]]
