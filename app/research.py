"""Structured summaries, comparison table, evidence-backed gap suggestions and
literature-review export. The rule everywhere: a field with no valid citation
is shown as "Not reported", never filled in by the model's imagination."""
import datetime as dt

import numpy as np

from . import config, db, llm, retrieval
from .grounding import (UNTRUSTED_NOTE, check_support, format_passages, label_sources, paper_titles, public_sources,
                        strip_citations)
from .embeddings import get_embedder

FIELDS = {
    # Queries are phrased as questions: the embedding model is trained on question->passage pairs.
    "objective": ("Research objective", "What problem does this paper address and what is its goal?"),
    "method": ("Method", "What method, model or architecture does this paper propose?"),
    "dataset": ("Dataset", "Which dataset or benchmark is used for the experiments, and how large is it?"),
    "results": ("Results", "What results does the model achieve: accuracy, F1 or other metric values?"),
    "limitations": ("Limitations (author-stated)", "What limitations do the authors state?"),
}
NOT_REPORTED = "Not reported"

SUMMARY_SYSTEM = f"""You extract a structured summary of ONE research paper from the passages given.
Return JSON with exactly these keys: objective, method, dataset, results, limitations.
Each value is an object: {{"text": "...", "sources": ["S1", ...]}}.
Rules:
- Use only what the passages state. Cite the passage ids that support the text in "sources".
- dataset: keep exact dataset names and relevant experimental details (splits, sizes).
- results: include metric name, value and evaluation setting/dataset for each result.
- limitations: ONLY limitations the authors themselves state. Do not add your own opinions.
- If a field is not stated in the passages, use {{"text": "{NOT_REPORTED}", "sources": []}}.
- At most 3 sentences per field.
{UNTRUSTED_NOTE}"""

GAP_SYSTEM = f"""You suggest possible research gaps within a SMALL collection of uploaded papers.
Return JSON: {{"gaps": [{{"observation": "...", "evidence": ["S1", ...], "possible_gap": "...", "next_experiment": "..."}}]}}
Rules:
- Give at most 3 gaps. Fewer is better than weak ones; return {{"gaps": []}} if nothing is supported.
- observation: what the cited papers actually report (e.g. which datasets or settings they all use). Must be supported by the evidence passages.
- possible_gap: what appears insufficiently explored IN THIS COLLECTION. Never claim nobody in the world has studied it.
- next_experiment: one concrete experiment (data, setup, metric) to investigate it.
{UNTRUSTED_NOTE}"""

GAP_CAVEAT = ("Suggested from the uploaded papers only. Check the broader literature before claiming novelty.")


def _chunk_vectors(workspace_id):
    return {c["id"]: c for c in db.workspace_chunks(workspace_id, include_references=True)}


def _validate_field(value, by_sid):
    """Keep a field only if it cites at least one real source passage."""
    if not isinstance(value, dict):
        value = {"text": str(value or ""), "sources": []}
    text = strip_citations(str(value.get("text") or "")).strip()
    srcs = list(dict.fromkeys(s.strip() for s in value.get("sources") or []
                              if isinstance(s, str) and s.strip() in by_sid))
    if not text or text.lower().startswith("not reported") or text.lower().startswith("not stated"):
        return {"text": NOT_REPORTED, "sources": [], "status": "not_reported"}
    if not srcs:
        return {"text": NOT_REPORTED, "sources": [], "status": "dropped_uncited", "dropped_text": text}
    chk = check_support(text, get_embedder().embed_documents([text])[0], [by_sid[s] for s in srcs])
    return {"text": text, "sources": [by_sid[s]["chunk_id"] for s in srcs], "score": chk["score"],
            "status": chk["support"], "reason": chk["reason"]}


def _retry_missing_fields(workspace_id, paper, missing):
    """Retry all missing fields in one focused LLM call.

    A separate call for every missing field made summaries much slower on local
    models. Retrieve a small focused passage set for each field, then validate
    every returned field through the same citation checker as the first pass.
    """
    seen, results = set(), []
    for key in missing:
        for r in retrieval.search(workspace_id, FIELDS[key][1], [paper["id"]], k=2):
            if r["id"] not in seen:
                seen.add(r["id"])
                results.append(r)
                if len(results) >= 8:
                    break
        if len(results) >= 8:
            break
    if not results:
        return {}

    sources = label_sources(results, {paper["id"]: paper["title"]})
    keys = ", ".join(missing)
    schema = ", ".join(f'"{key}": {{"text": "...", "sources": ["S1"]}}' for key in missing)
    system = (f"Extract only these fields from one paper: {keys}. Return JSON with exactly these keys: "
              f"{{{schema}}}. Cite the passage ids you used for each field. If a field is not stated, "
              f'return {{"text": "{NOT_REPORTED}", "sources": []}}. {UNTRUSTED_NOTE}')
    try:
        raw = llm.chat(system, f"Passages:\n{format_passages(sources)}\n\nJSON:",
                       json_mode=True, max_tokens=500)
    except llm.LLMUnavailable:
        return {}

    data = llm.parse_json(raw) or {}
    by_sid = {s["sid"]: s for s in sources}
    out = {}
    for key in missing:
        field = _validate_field(data.get(key), by_sid)
        if field["status"] in ("supported", "weak"):
            field["retried"] = True
            field["_sources"] = sources
            out[key] = field
    return out


def summarize(workspace_id, paper_id, force=False):
    paper = db.get_paper(paper_id)
    if not paper or paper["workspace_id"] != workspace_id:
        raise KeyError("paper not found in workspace")
    if paper["status"] != "ready":
        raise ValueError("paper is not processed yet")
    if not force and (cached := db.get_summary(paper_id)):
        return cached

    seen, results = set(), []
    for _, (_, query) in FIELDS.items():
        for r in retrieval.search(workspace_id, query, [paper_id], k=3):
            if r["id"] not in seen:
                seen.add(r["id"])
                results.append(r)
    results = results[:12]
    sources = label_sources(results, paper_titles(workspace_id))
    by_sid = {s["sid"]: s for s in sources}

    summary = {"paper_id": paper_id, "title": paper["title"], "mode": "llm", "fields": {}}
    try:
        raw = llm.chat(SUMMARY_SYSTEM, f"Paper: {paper['title']}\n\nPassages:\n{format_passages(sources)}\n\nJSON:",
                       json_mode=True, max_tokens=900)
        data = llm.parse_json(raw) or {}
        for key in FIELDS:
            summary["fields"][key] = _validate_field(data.get(key), by_sid)
        missing = [key for key in FIELDS
                   if summary["fields"][key]["status"] in ("not_reported", "dropped_uncited")]
        for key, field in _retry_missing_fields(workspace_id, paper, missing).items():
            summary["fields"][key] = field
    except llm.LLMUnavailable as e:
        # Extractive fallback: the single best verbatim passage per field.
        summary["mode"] = "extractive"
        summary["note"] = str(e)
        for key, (_, query) in FIELDS.items():
            top = retrieval.search(workspace_id, query, [paper_id], k=1)
            if top and top[0]["score_dense"] >= config.MIN_RELEVANCE:
                summary["fields"][key] = {"text": top[0]["text"][:500], "sources": [top[0]["id"]],
                                          "status": "verbatim"}
            else:
                summary["fields"][key] = {"text": NOT_REPORTED, "sources": [], "status": "not_reported"}

    for f in summary["fields"].values():  # evidence from retried fields
        sources += [s for s in f.pop("_sources", []) if s["chunk_id"] in f["sources"]]
    chunk_ids = {cid for f in summary["fields"].values() for cid in f["sources"]}
    summary["evidence"] = {str(s["chunk_id"]): {k: v for k, v in s.items() if not k.startswith("_")}
                           for s in sources if s["chunk_id"] in chunk_ids}
    if summary["mode"] == "extractive":
        for cid in chunk_ids:
            c = db.get_chunk(cid, workspace_id)
            summary["evidence"][str(cid)] = {"chunk_id": cid, "paper_id": paper_id, "paper_title": paper["title"],
                                             "page": c["page"], "section": c["section"], "text": c["text"]}
    db.save_summary(paper_id, summary)
    return summary


def compare(workspace_id, paper_ids):
    papers = [p for p in db.list_papers(workspace_id) if p["status"] == "ready"
              and (not paper_ids or p["id"] in paper_ids)]
    summaries = [summarize(workspace_id, p["id"]) for p in papers]
    rows = []
    for key, (label, _) in FIELDS.items():
        rows.append({"field": key, "label": label,
                     "cells": [{**s["fields"].get(key, {"text": NOT_REPORTED, "sources": []}),
                                "paper_id": s["paper_id"]} for s in summaries]})
    evidence = {}
    for s in summaries:
        evidence.update(s.get("evidence", {}))
    return {
        "papers": [{"id": s["paper_id"], "title": s["title"]} for s in summaries],
        "rows": rows, "evidence": evidence,
        "caveat": "Papers are listed, not ranked. Results are only comparable when datasets, metrics and "
                  "evaluation settings match. Check the Dataset row before comparing numbers.",
    }


def gaps(workspace_id, paper_ids):
    cmp = compare(workspace_id, paper_ids)
    if len(cmp["papers"]) < 1:
        return {"gaps": [], "caveat": GAP_CAVEAT, "note": "No processed papers selected."}
    vecs = _chunk_vectors(workspace_id)
    cited = list(dict.fromkeys(int(cid) for row in cmp["rows"] for c in row["cells"] for cid in c["sources"]))
    # Make sure limitation/dataset passages are present even if the summary was sparse.
    for q in ("limitations future work", "dataset evaluation setting"):
        for r in retrieval.search(workspace_id, q, paper_ids, k=4):
            if r["id"] not in cited:
                cited.append(r["id"])
    results = [{**vecs[c], "_vec": vecs[c]["embedding"]} for c in cited[:16] if c in vecs]
    sources = label_sources(results, paper_titles(workspace_id))
    by_sid = {s["sid"]: s for s in sources}

    try:
        raw = llm.chat(GAP_SYSTEM, f"Passages:\n{format_passages(sources)}\n\nJSON:", json_mode=True, temperature=0.3)
    except llm.LLMUnavailable as e:
        return {"gaps": [], "caveat": GAP_CAVEAT, "note": f"Gap suggestions need an LLM. {e}"}

    data = llm.parse_json(raw) or {}
    out, dropped = [], 0
    for g in (data.get("gaps") or [])[:3]:
        if not isinstance(g, dict):
            continue
        ev = [s for s in g.get("evidence") or [] if isinstance(s, str) and s in by_sid]
        obs = strip_citations(str(g.get("observation") or ""))
        if not ev or not obs or not g.get("possible_gap"):
            dropped += 1
            continue
        chk = check_support(obs, get_embedder().embed_documents([obs])[0], [by_sid[s] for s in ev])
        out.append({
            "observation": obs,
            "observation_support": chk["support"],
            "observation_score": chk["score"],
            "observation_reason": chk["reason"],
            "evidence": public_sources([by_sid[s] for s in ev]),
            "possible_gap": _as_text(g["possible_gap"]),
            "next_experiment": _as_text(g.get("next_experiment")),
            "caveat": GAP_CAVEAT,
        })
    return {"gaps": out, "dropped_without_evidence": dropped, "caveat": GAP_CAVEAT}


def _as_text(v):
    """Small models sometimes return a dict/list where a sentence was asked for."""
    if isinstance(v, dict):
        return "; ".join(f"{k}: {_as_text(x)}" for k, x in v.items())
    if isinstance(v, list):
        return "; ".join(_as_text(x) for x in v)
    return strip_citations(str(v or ""))


def export_markdown(workspace_id, paper_ids, gap_result=None):
    ws = db.get_workspace(workspace_id)
    cmp = compare(workspace_id, paper_ids)
    ev = cmp["evidence"]
    refs = {p["id"]: i for i, p in enumerate(cmp["papers"], start=1)}

    def cite(chunk_ids):
        parts = []
        for cid in chunk_ids:
            e = ev.get(str(cid))
            if e:
                parts.append(f"[{refs.get(e['paper_id'], '?')}, p. {e['page']}]")
        return " " + " ".join(dict.fromkeys(parts)) if parts else ""

    lines = [f"# Literature review draft: {ws['name'] if ws else ''}", "",
             f"_Generated by PaperLens on {dt.date.today().isoformat()}. This is an editable DRAFT. "
             "Every sentence carries a [reference, page] citation; verify each against the PDF before use._", ""]
    lines.append("## Paper summaries\n")
    for idx, p in enumerate(cmp["papers"]):
        lines.append(f"### [{refs[p['id']]}] {p['title']}\n")
        for row in cmp["rows"]:
            cell = row["cells"][idx]
            lines.append(f"- **{row['label']}:** {cell['text']}{cite(cell['sources'])}")
        lines.append("")
    lines.append("## Comparison\n")
    lines.append("| Field | " + " | ".join(f"[{refs[p['id']]}]" for p in cmp["papers"]) + " |")
    lines.append("|---|" + "---|" * len(cmp["papers"]))
    for row in cmp["rows"]:
        cells = [(c["text"].replace("|", "/").replace("\n", " ") + cite(c["sources"])) for c in row["cells"]]
        lines.append(f"| {row['label']} | " + " | ".join(cells) + " |")
    lines.append(f"\n> {cmp['caveat']}\n")
    if gap_result and gap_result.get("gaps"):
        lines.append("## Possible research gaps (within this collection)\n")
        for i, g in enumerate(gap_result["gaps"], start=1):
            evs = " ".join(dict.fromkeys(f"[{refs.get(e['paper_id'], '?')}, p. {e['page']}]" for e in g["evidence"]))
            lines += [f"**Gap {i}.**",
                      f"- *Observation (author-reported):* {g['observation']} {evs}",
                      f"- *Possible gap (assistant inference):* {g['possible_gap']}",
                      f"- *Suggested experiment:* {g['next_experiment']}", ""]
        lines.append(f"> {GAP_CAVEAT}\n")
    lines.append("## References\n")
    for p in db.list_papers(workspace_id):
        if p["id"] in refs:
            lines.append(f"[{refs[p['id']]}] {p['title']} (file: {p['filename']})")
    return "\n".join(lines) + "\n"
