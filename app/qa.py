"""Question answering with verifiable citations and honest missing-evidence handling."""
import re

from . import config, llm, retrieval
from .grounding import (META, UNTRUSTED_NOTE, extract_citations, format_passages, label_sources, paper_titles,
                        public_sources, verify)

NOT_FOUND = "Not found in the uploaded papers."

SYSTEM = f"""You are PaperLens, a careful research assistant. Answer ONLY from the passages provided.

Rules:
1. Every factual sentence must end with one or more citations in square brackets using passage ids, e.g. [S1] or [S2, S4].
2. Use only facts stated in the passages. Do not use outside knowledge. Do not invent numbers, datasets or names.
3. If the passages contain nothing relevant to the question, reply with only the word NOT_FOUND and nothing else.
4. If the question contains a false or unsupported assumption, do NOT write NOT_FOUND. Start with
   "The papers do not support that assumption." and then state what the passages actually say, with citations.
5. If papers report results on different datasets or settings, say they are not directly comparable instead of ranking them.
6. Be concise: at most 6 sentences. Name the paper when comparing papers.

Example of the required citation style:
TrustNet reaches an F1 of 0.91 on NewsTrust-10K [S2]. It is evaluated only on English articles [S4].
{UNTRUSTED_NOTE}"""
NOT_FOUND_PREFIX = re.compile(r"^\s*NOT[_ ]FOUND[.:]?\s*", re.I)


def answer(workspace_id, question, paper_ids=None, mode="hybrid"):
    question = (question or "").strip()[:2000]
    if not question:
        return {"status": "error", "answer": "Please enter a question."}

    results = retrieval.search_diverse(workspace_id, question, paper_ids, k=config.TOP_K, mode=mode)
    if not results:
        return {"status": "not_found", "answer": "No processed papers are selected in this workspace.",
                "sentences": [], "sources": []}

    sources = label_sources(results, paper_titles(workspace_id))
    relevance = retrieval.best_relevance(results)

    if relevance < config.MIN_RELEVANCE:
        return {"status": "not_found", "answer": NOT_FOUND, "relevance": relevance, "sentences": [],
                "note": "No passage was relevant enough to answer from. The closest passages are shown for checking.",
                "sources": public_sources(sources[:3])}

    user = f"Passages:\n{format_passages(sources)}\n\nQuestion: {question}\n\nAnswer with citations:"
    try:
        text = llm.chat(SYSTEM, user).strip()
    except llm.LLMUnavailable as e:
        return _extractive(sources, relevance, reason=str(e))

    if NOT_FOUND_PREFIX.match(text):
        rest = NOT_FOUND_PREFIX.sub("", text, count=1).strip()
        if not extract_citations(rest):
            return {"status": "not_found", "answer": NOT_FOUND, "relevance": relevance, "sentences": [],
                    "note": "The model judged that the retrieved passages do not answer this question.",
                    "sources": public_sources(sources[:3])}
        # Small models sometimes write NOT_FOUND and then a cited correction of a false premise.
        text = "The papers do not directly answer this as asked. " + rest

    sentences, coverage = verify(text, sources)
    if sentences and all(META.match(s["text"]) for s in sentences):
        # Every sentence only says the evidence is missing: report it as such, whatever it cites.
        return {"status": "not_found", "answer": NOT_FOUND, "relevance": relevance, "sentences": [],
                "note": "Model: " + " ".join(s["text"] for s in sentences), "sources": public_sources(sources[:3])}
    used = {c for s in sentences for c in s["citations"]}
    status = "answered" if used else "unverified"
    return {"status": status, "answer": text, "sentences": sentences, "coverage": coverage,
            "relevance": relevance, "sources": public_sources(sources, used or None),
            "note": None if used else "The model gave no valid citations. Treat this answer as unverified."}


def _extractive(sources, relevance, reason):
    top = sources[:3]
    return {"status": "extractive", "relevance": relevance,
            "answer": "No LLM is available, so here are the most relevant passages (verbatim).",
            "note": reason,
            "sentences": [{"text": s["text"], "citations": [s["sid"]], "support": "verbatim", "score": s["score"]}
                          for s in top],
            "sources": public_sources(top)}
