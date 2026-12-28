"""Repeatable evaluation.

    python eval/run_eval.py                       # all cases, sample papers
    python eval/run_eval.py --split dev           # tune only on dev cases
    python eval/run_eval.py --papers-dir my_pdfs --testset my_testset.json

Measures retrieval hit@5 for dense / bm25 / hybrid, plus answer checks,
missing-evidence handling, citation coverage and citation support.
Automatic string checks are a first pass only: also review the CSV by hand
(the 'manual_verdict' column) before reporting numbers."""
import argparse
import csv
import datetime as dt
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PAPERLENS_DATA_DIR", tempfile.mkdtemp(prefix="paperlens-eval-"))
sys.path.insert(0, str(ROOT))

from app import config, db, qa, retrieval  # noqa: E402
from app.main import process_paper  # noqa: E402


def setup(papers_dir, names):
    db.connect()
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    wid = db.create_workspace("eval")["id"]
    ids = {}
    for n in names:
        pid = os.urandom(6).hex()
        dest = config.UPLOAD_DIR / f"{pid}.pdf"
        dest.write_bytes((Path(papers_dir) / n).read_bytes())
        db.add_paper(wid, n, dest, pid)
        process_paper(pid)
        p = db.get_paper(pid)
        if p["status"] != "ready":
            sys.exit(f"{n} failed: {p['error']}")
        ids[n] = pid
    return wid, ids


CORRECTION = ("not support", "not stated", "no evidence", "not evaluated", "not even", "do not mention",
              "does not mention", "incorrect", "not reported", "not directly answer")


def retrieve(wid, question, mode):
    if mode == "hybrid+diverse":  # what the Q&A pipeline actually uses
        return retrieval.search_diverse(wid, question, k=5)
    return retrieval.search(wid, question, k=5, mode=mode)


def support_hits(wid, ids, case, mode):
    """(any support found in top 5, ALL support found in top 5).
    A support entry is [file, page] or [file, page, snippet]; with a snippet the
    exact passage must be retrieved, not merely another passage on that page."""
    got = retrieve(wid, case["question"], mode)

    def found(s):
        return any(r["paper_id"] == ids[s[0]] and r["page"] == s[1]
                   and (len(s) < 3 or s[2].lower() in r["text"].lower()) for r in got)
    hits = [found(s) for s in case.get("support", [])]
    return any(hits), all(hits)


def check_answer(case, r):
    text = (r.get("answer") or "").lower()
    if case.get("expect_not_found"):
        return r["status"] == "not_found"
    if r["status"] == "not_found":
        return False
    ok = all(s.lower() in text for s in case.get("must_contain", []))
    if case.get("expect_correction"):  # misleading question: the false premise must be rejected
        ok = ok and any(p in text for p in CORRECTION)
    return ok and not any(s.lower() in text for s in case.get("must_not_contain", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--papers-dir", default=ROOT / "sample_papers")
    ap.add_argument("--testset", default=ROOT / "eval" / "testset.json")
    ap.add_argument("--split", choices=["dev", "heldout", "all"], default="all")
    ap.add_argument("--no-llm", action="store_true", help="retrieval metrics only")
    args = ap.parse_args()

    ts = json.loads(Path(args.testset).read_text(encoding="utf-8"))
    cases = [c for c in ts["cases"] if args.split == "all" or c["split"] == args.split]
    wid, ids = setup(args.papers_dir, ts["papers"])

    modes = ("dense", "bm25", "hybrid", "hybrid+diverse")
    rows, ret, full = [], {m: [] for m in modes}, {m: [] for m in modes}
    for c in cases:
        row = {"id": c["id"], "type": c["type"], "split": c["split"], "question": c["question"]}
        if c.get("support"):
            for m in modes:
                anyhit, allhit = support_hits(wid, ids, c, m)
                ret[m].append(anyhit)
                full[m].append(allhit)
                row[f"hit5_{m}"], row[f"all5_{m}"] = anyhit, allhit
        if not args.no_llm:
            t = time.time()
            r = qa.answer(wid, c["question"])
            cov = r.get("coverage") or {}
            row.update(status=r["status"], passed_auto=check_answer(c, r), seconds=round(time.time() - t, 1),
                       answer=r["answer"].replace("\n", " "), sentences=cov.get("sentences", 0),
                       cited=cov.get("cited", 0), supported=cov.get("supported", 0), manual_verdict="")
            print(f"[{c['id']}] {row['status']:<10} auto={'PASS' if row['passed_auto'] else 'FAIL'}  {c['question'][:60]}")
        rows.append(row)

    pct = lambda xs: f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "n/a"
    summary = {"date": dt.datetime.now().isoformat(timespec="seconds"), "split": args.split,
               "llm": f"{config.LLM_PROVIDER}:{config.OLLAMA_MODEL if config.LLM_PROVIDER == 'ollama' else config.OPENAI_MODEL}",
               "embed_model": config.EMBED_MODEL, "min_relevance": config.MIN_RELEVANCE,
               "retrieval_hit@5 (any support page)": {m: pct(v) for m, v in ret.items()},
               "retrieval_all@5 (every support page)": {m: pct(v) for m, v in full.items()}}
    if not args.no_llm:
        answerable = [r for r in rows if r["type"] != "unanswerable"]
        unans = [r for r in rows if r["type"] == "unanswerable"]
        sent = sum(r["sentences"] for r in rows)
        cited = sum(r["cited"] for r in rows)
        summary.update({
            "answer_correct_auto (answerable)": pct([r["passed_auto"] for r in answerable]),
            "unanswerable_handled": pct([r["passed_auto"] for r in unans]),
            "misleading_handled_auto": pct([r["passed_auto"] for r in rows if r["type"] == "misleading"]),
            "citation_coverage (cited/factual sentences)": f"{100 * cited / max(sent, 1):.0f}% ({cited}/{sent})",
            "citation_support (supported/cited, automatic)": f"{100 * sum(r['supported'] for r in rows) / max(cited, 1):.0f}%",
            "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2] if rows else 0,
        })

    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / f"{stamp}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    with open(out / f"{stamp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                                                if k in rows[0] else 99))
        w.writeheader()
        w.writerows(rows)
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nSaved eval/results/{stamp}.json and .csv (fill in 'manual_verdict' by hand).")


if __name__ == "__main__":
    main()
