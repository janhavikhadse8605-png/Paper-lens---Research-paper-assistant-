"""Hybrid retrieval: dense (embeddings) + sparse (BM25), merged with
Reciprocal Rank Fusion. BM25 catches exact model/dataset names such as
"ResNet-50" or "SQuAD v2" that embeddings tend to blur.

`mode` lets the evaluation script compare dense / bm25 / hybrid so the extra
complexity is only kept if it measurably helps."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

from . import config, db
from .embeddings import get_embedder

TOKEN = re.compile(r"[a-z0-9]+(?:[\-\.][a-z0-9]+)*")
STOP = set("a an the of in on for to and or is are was were be by with as at from that this which what how "
           "does do did it its their they we our paper papers study use used using".split())
RRF_K = 60


def _stem(t):
    # Minimal plural folding so "datasets" matches "dataset"; keeps "ResNet-50", "F1", "bias".
    return t[:-1] if len(t) > 4 and t.endswith("s") and not t.endswith(("ss", "us", "is")) and t.isalpha() else t


def tokenize(text):
    return [_stem(t) for t in TOKEN.findall(text.lower()) if t not in STOP]


def search(workspace_id, query, paper_ids=None, k=config.TOP_K, mode="hybrid", include_references=False):
    """Return top-k chunks (dicts) with `score_dense`, `score_bm25`, `score`."""
    chunks = db.workspace_chunks(workspace_id, paper_ids, include_references)
    if not chunks or not query.strip():
        return []

    qv = get_embedder().embed_query(query)
    mat = np.stack([c["embedding"] for c in chunks])
    dense = mat @ qv

    toks = tokenize(query)
    bm = BM25Okapi([tokenize(f"{c.get('paper_title') or ''} {c['section']} {c['text']}") for c in chunks]).get_scores(toks) if toks \
        else np.zeros(len(chunks))

    if mode == "dense":
        fused = dense.copy()
    elif mode == "bm25":
        fused = np.asarray(bm, dtype=float)
    else:
        fused = np.zeros(len(chunks))
        for scores in (dense, bm):
            for rank, idx in enumerate(np.argsort(-np.asarray(scores))):
                fused[idx] += 1.0 / (RRF_K + rank + 1)

    out = []
    for idx in np.argsort(-fused)[:k]:
        c = dict(chunks[idx])
        c.pop("embedding")
        c.update(score=float(fused[idx]), score_dense=float(dense[idx]), score_bm25=float(bm[idx]))
        c["_vec"] = mat[idx]
        out.append(c)
    return out


def search_diverse(workspace_id, query, paper_ids=None, k=config.TOP_K, mode="hybrid", per_paper=2):
    """Top-k plus up to `per_paper` relevant passages of every under-represented paper.
    Without this, cross-paper questions get context from only the 1-2 papers
    whose wording happens to match best, and the others are silently ignored."""
    pool = search(workspace_id, query, paper_ids, k=10_000, mode=mode)
    top = pool[:k]
    count = {}
    for r in top:
        count[r["paper_id"]] = count.get(r["paper_id"], 0) + 1
    for r in pool[k:]:
        if count.get(r["paper_id"], 0) < per_paper and r["score_dense"] >= config.MIN_RELEVANCE:
            top.append(r)
            count[r["paper_id"]] = count.get(r["paper_id"], 0) + 1
    return top


def best_relevance(results):
    return max((r["score_dense"] for r in results), default=0.0)
