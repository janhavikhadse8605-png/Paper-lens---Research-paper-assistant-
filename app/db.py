"""SQLite storage. Chunks keep their embedding as a float32 blob, which is
plenty for <=10 papers per workspace and avoids running a vector DB server."""
import json
import sqlite3
import threading
import time
import uuid

import numpy as np

from . import config

_lock = threading.RLock()
_conn: sqlite3.Connection | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    filename TEXT NOT NULL, title TEXT, path TEXT NOT NULL,
    status TEXT NOT NULL, error TEXT, warnings TEXT DEFAULT '[]',
    n_pages INTEGER DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    workspace_id TEXT NOT NULL,
    page INTEGER NOT NULL, section TEXT, text TEXT NOT NULL,
    bboxes TEXT NOT NULL, is_reference INTEGER DEFAULT 0, embedding BLOB);
CREATE INDEX IF NOT EXISTS idx_chunks_ws ON chunks(workspace_id);
CREATE TABLE IF NOT EXISTS summaries (
    paper_id TEXT PRIMARY KEY REFERENCES papers(id) ON DELETE CASCADE,
    data TEXT NOT NULL, created_at REAL NOT NULL);
"""


def connect(path=None):
    global _conn
    with _lock:
        if _conn is not None:
            _conn.close()
        p = path or config.DB_PATH
        if str(p) != ":memory:":
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        _conn = sqlite3.connect(str(p), check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA foreign_keys = ON")
        _conn.executescript(SCHEMA)
        _conn.commit()
    return _conn


def conn() -> sqlite3.Connection:
    return _conn or connect()


def q(sql, args=(), one=False):
    with _lock:
        rows = conn().execute(sql, args).fetchall()
    return (rows[0] if rows else None) if one else rows


def ex(sql, args=()):
    with _lock:
        cur = conn().execute(sql, args)
        conn().commit()
        return cur


# ---- workspaces -------------------------------------------------------------
def create_workspace(name):
    wid = uuid.uuid4().hex[:12]
    ex("INSERT INTO workspaces VALUES (?,?,?)", (wid, name.strip()[:80] or "Untitled", time.time()))
    return get_workspace(wid)


def get_workspace(wid):
    r = q("SELECT * FROM workspaces WHERE id=?", (wid,), one=True)
    return dict(r) if r else None


def list_workspaces():
    return [dict(r) for r in q("SELECT * FROM workspaces ORDER BY created_at")]


def delete_workspace(wid):
    ex("DELETE FROM workspaces WHERE id=?", (wid,))


# ---- papers -----------------------------------------------------------------
def _paper(r):
    if r is None:
        return None
    d = dict(r)
    d["warnings"] = json.loads(d.get("warnings") or "[]")
    return d


def add_paper(workspace_id, filename, path, paper_id):
    ex("INSERT INTO papers (id, workspace_id, filename, path, status, created_at) VALUES (?,?,?,?,?,?)",
       (paper_id, workspace_id, filename, str(path), "queued", time.time()))
    return get_paper(paper_id)


def get_paper(pid):
    return _paper(q("SELECT * FROM papers WHERE id=?", (pid,), one=True))


def list_papers(workspace_id):
    return [_paper(r) for r in q("SELECT * FROM papers WHERE workspace_id=? ORDER BY created_at", (workspace_id,))]


def update_paper(pid, **fields):
    if "warnings" in fields:
        fields["warnings"] = json.dumps(fields["warnings"])
    cols = ", ".join(f"{k}=?" for k in fields)
    ex(f"UPDATE papers SET {cols} WHERE id=?", (*fields.values(), pid))


def delete_paper(pid):
    ex("DELETE FROM papers WHERE id=?", (pid,))


# ---- chunks -----------------------------------------------------------------
def insert_chunks(paper_id, workspace_id, chunks, embeddings):
    with _lock:
        c = conn()
        c.execute("DELETE FROM chunks WHERE paper_id=?", (paper_id,))
        c.executemany(
            "INSERT INTO chunks (paper_id, workspace_id, page, section, text, bboxes, is_reference, embedding)"
            " VALUES (?,?,?,?,?,?,?,?)",
            [(paper_id, workspace_id, ch["page"], ch["section"], ch["text"], json.dumps(ch["bboxes"]),
              int(ch["is_reference"]), np.asarray(e, dtype=np.float32).tobytes())
             for ch, e in zip(chunks, embeddings)])
        c.commit()


def _chunk(r, with_embedding=False):
    d = dict(r)
    d["bboxes"] = json.loads(d["bboxes"])
    emb = d.pop("embedding", None)
    if with_embedding:
        d["embedding"] = np.frombuffer(emb, dtype=np.float32) if emb else None
    return d


def workspace_chunks(workspace_id, paper_ids=None, include_references=False):
    """The ONLY way retrieval reads chunks: always scoped to one workspace."""
    sql = ("SELECT c.*, p.title AS paper_title FROM chunks c JOIN papers p ON p.id=c.paper_id "
           "WHERE c.workspace_id=? AND p.workspace_id=? AND p.status='ready'")
    args = [workspace_id, workspace_id]
    if paper_ids:
        sql += f" AND c.paper_id IN ({','.join('?' * len(paper_ids))})"
        args += list(paper_ids)
    if not include_references:
        sql += " AND c.is_reference=0"
    return [_chunk(r, True) for r in q(sql + " ORDER BY c.id", args)]


def get_chunk(chunk_id, workspace_id):
    r = q("SELECT * FROM chunks WHERE id=? AND workspace_id=?", (chunk_id, workspace_id), one=True)
    return _chunk(r) if r else None


# ---- summaries --------------------------------------------------------------
def save_summary(paper_id, data):
    ex("INSERT OR REPLACE INTO summaries VALUES (?,?,?)", (paper_id, json.dumps(data), time.time()))


def get_summary(paper_id):
    r = q("SELECT data FROM summaries WHERE paper_id=?", (paper_id,), one=True)
    return json.loads(r["data"]) if r else None
