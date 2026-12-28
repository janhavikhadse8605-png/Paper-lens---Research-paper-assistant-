"""FastAPI app. Every route that touches papers or chunks takes the workspace
id and checks ownership, so one workspace can never read another's papers."""
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config, db, llm, qa, research
from .embeddings import get_embedder
from .grounding import redact_injections
from .pdf_processing import ExtractionError, extract, render_highlight

STATIC = Path(__file__).parent / "static"
_jobs = threading.Semaphore(1)  # process one PDF at a time; CPU embedding is the bottleneck


@asynccontextmanager
async def lifespan(_app):
    db.conn()
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    # Papers interrupted by a restart would otherwise stay "processing" forever.
    db.ex("UPDATE papers SET status='error', error='Processing was interrupted; delete and re-upload.' "
          "WHERE status IN ('queued','processing')")
    yield


app = FastAPI(title="PaperLens", lifespan=lifespan)


# ---- helpers ----------------------------------------------------------------
def _ws(wid):
    ws = db.get_workspace(wid)
    if not ws:
        raise HTTPException(404, "Workspace not found")
    return ws


def _paper(wid, pid):
    p = db.get_paper(pid)
    if not p or p["workspace_id"] != wid:
        raise HTTPException(404, "Paper not found in this workspace")
    return p


def _clean_paper(p):
    return {k: v for k, v in p.items() if k != "path"}


def process_paper(paper_id):
    with _jobs:
        p = db.get_paper(paper_id)
        if not p:
            return
        db.update_paper(paper_id, status="processing")
        try:
            result = extract(p["path"])
            if not result["chunks"]:
                db.update_paper(paper_id, status="error", title=result["title"], n_pages=result["n_pages"],
                                warnings=result["warnings"],
                                error="No text could be extracted (scanned PDFs need OCR, not supported yet).")
                return
            # Context-preserving chunks: a passage like "We use the X-Claims benchmark" never names its
            # paper, so prepend title + section before embedding.
            # Embed the redacted text so instruction-like sentences can never "support" a claim.
            texts = [f"{result['title']} | {c['section']}: {redact_injections(c['text'])[0]}" for c in result["chunks"]]
            vecs = get_embedder().embed_documents(texts)
            db.insert_chunks(paper_id, p["workspace_id"], result["chunks"], vecs)
            db.update_paper(paper_id, status="ready", title=result["title"], n_pages=result["n_pages"],
                            warnings=result["warnings"], error=None)
        except ExtractionError as e:
            db.update_paper(paper_id, status="error", error=str(e))
        except Exception as e:  # never leave a paper stuck in "processing"
            db.update_paper(paper_id, status="error", error=f"Unexpected processing error: {e}")


# ---- system -----------------------------------------------------------------
@app.get("/api/status")
def status():
    return {"llm": llm.status(), "embed_model": config.EMBED_MODEL,
            "max_papers": config.MAX_PAPERS_PER_WORKSPACE, "max_upload_mb": config.MAX_UPLOAD_MB}


# ---- workspaces ---------------------------------------------------------------
class WorkspaceIn(BaseModel):
    name: str


@app.get("/api/workspaces")
def list_workspaces():
    return db.list_workspaces()


@app.post("/api/workspaces")
def create_workspace(body: WorkspaceIn):
    return db.create_workspace(body.name)


@app.delete("/api/workspaces/{wid}")
def delete_workspace(wid: str):
    _ws(wid)
    for p in db.list_papers(wid):
        Path(p["path"]).unlink(missing_ok=True)
    db.delete_workspace(wid)
    return {"deleted": wid}


# ---- papers -------------------------------------------------------------------
@app.get("/api/workspaces/{wid}/papers")
def list_papers(wid: str):
    _ws(wid)
    return [_clean_paper(p) for p in db.list_papers(wid)]


@app.post("/api/workspaces/{wid}/papers")
async def upload(wid: str, files: list[UploadFile] = File(...)):
    _ws(wid)
    existing = len(db.list_papers(wid))
    if existing + len(files) > config.MAX_PAPERS_PER_WORKSPACE:
        raise HTTPException(400, f"Limit is {config.MAX_PAPERS_PER_WORKSPACE} papers per workspace "
                                 f"({existing} already uploaded).")
    created, errors = [], []
    for f in files:
        name = Path(f.filename or "paper.pdf").name[:200]
        data = await f.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
            errors.append(f"{name}: larger than {config.MAX_UPLOAD_MB} MB")
            continue
        if not data.startswith(b"%PDF"):
            errors.append(f"{name}: not a PDF file")
            continue
        pid = uuid.uuid4().hex[:12]
        path = config.UPLOAD_DIR / f"{pid}.pdf"  # never trust the client filename for paths
        path.write_bytes(data)
        created.append(_clean_paper(db.add_paper(wid, name, path, pid)))
        threading.Thread(target=process_paper, args=(pid,), daemon=True).start()
    if not created and errors:
        raise HTTPException(400, "; ".join(errors))
    return {"papers": created, "errors": errors}


@app.delete("/api/workspaces/{wid}/papers/{pid}")
def delete_paper(wid: str, pid: str):
    p = _paper(wid, pid)
    Path(p["path"]).unlink(missing_ok=True)
    db.delete_paper(pid)
    return {"deleted": pid}


@app.get("/api/workspaces/{wid}/papers/{pid}/file")
def paper_file(wid: str, pid: str):
    p = _paper(wid, pid)
    return FileResponse(p["path"], media_type="application/pdf", filename=p["filename"],
                        content_disposition_type="inline")


@app.get("/api/workspaces/{wid}/chunks/{cid}")
def chunk(wid: str, cid: int):
    _ws(wid)
    c = db.get_chunk(cid, wid)
    if not c:
        raise HTTPException(404, "Passage not found in this workspace")
    p = db.get_paper(c["paper_id"])
    return {**c, "paper_title": p["title"], "n_pages": p["n_pages"]}


@app.get("/api/workspaces/{wid}/chunks/{cid}/page.png")
def chunk_page(wid: str, cid: int):
    _ws(wid)
    c = db.get_chunk(cid, wid)
    if not c:
        raise HTTPException(404, "Passage not found in this workspace")
    png = render_highlight(db.get_paper(c["paper_id"])["path"], c["page"], c["bboxes"])
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


# ---- research workflow ---------------------------------------------------------
class AskIn(BaseModel):
    question: str
    paper_ids: list[str] | None = None


class PapersIn(BaseModel):
    paper_ids: list[str] | None = None
    force: bool = False
    gaps: dict | None = None


def _check_ids(wid, ids):
    for pid in ids or []:
        _paper(wid, pid)
    return ids or None


@app.post("/api/workspaces/{wid}/ask")
def ask(wid: str, body: AskIn):
    _ws(wid)
    return qa.answer(wid, body.question, _check_ids(wid, body.paper_ids))


@app.post("/api/workspaces/{wid}/papers/{pid}/summary")
def summary(wid: str, pid: str, body: PapersIn | None = None):
    _paper(wid, pid)
    try:
        return research.summarize(wid, pid, force=bool(body and body.force))
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post("/api/workspaces/{wid}/compare")
def compare(wid: str, body: PapersIn):
    _ws(wid)
    return research.compare(wid, _check_ids(wid, body.paper_ids))


@app.post("/api/workspaces/{wid}/gaps")
def gaps(wid: str, body: PapersIn):
    _ws(wid)
    return research.gaps(wid, _check_ids(wid, body.paper_ids))


@app.post("/api/workspaces/{wid}/export", response_class=PlainTextResponse)
def export(wid: str, body: PapersIn):
    _ws(wid)
    return research.export_markdown(wid, _check_ids(wid, body.paper_ids), body.gaps)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
