// PaperLens frontend. All PDF-derived text is escaped before rendering:
// papers are untrusted input.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const state = { ws: null, papers: [], selected: new Set(), lastGaps: null, poll: null };

async function api(path, opts = {}) {
  const r = await fetch(path, { headers: opts.body && !(opts.body instanceof FormData) ? { "Content-Type": "application/json" } : {}, ...opts });
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return (r.headers.get("content-type") || "").includes("json") ? r.json() : r.text();
}
const post = (path, data) => api(path, { method: "POST", body: JSON.stringify(data || {}) });
const wsPath = (p = "") => `/api/workspaces/${state.ws}${p}`;
const selectedIds = () => [...state.selected].filter((id) => state.papers.some((p) => p.id === id && p.status === "ready"));

// ---- status ---------------------------------------------------------------
async function loadStatus() {
  const s = await api("/api/status");
  const el = $("#llm-status");
  el.textContent = s.llm.available ? `LLM: ${s.llm.provider} · ${s.llm.model}` : `LLM unavailable: ${s.llm.detail}`;
  el.className = "pill " + (s.llm.available ? "ok" : "bad");
  el.title = s.llm.available ? "Free local model" : "Answers fall back to verbatim passages (extractive mode)";
}

// ---- workspaces -------------------------------------------------------------
async function loadWorkspaces(selectId) {
  let list = await api("/api/workspaces");
  if (!list.length) list = [await post("/api/workspaces", { name: "My literature review" })];
  const sel = $("#ws-select");
  sel.innerHTML = list.map((w) => `<option value="${esc(w.id)}">${esc(w.name)}</option>`).join("");
  const saved = selectId || localStorage.getItem("ws");
  state.ws = list.some((w) => w.id === saved) ? saved : list[0].id;
  sel.value = state.ws;
  await switchWorkspace();
}

async function switchWorkspace() {
  try { localStorage.setItem("ws", state.ws); } catch {}
  state.selected.clear(); state.lastGaps = null;
  ["#answers", "#summaries", "#compare", "#gaps"].forEach((s) => ($(s).innerHTML = ""));
  $("#export-text").value = ""; $("#download-btn").disabled = true;
  closeEvidence();
  await loadPapers(true);
}

$("#ws-select").onchange = (e) => { state.ws = e.target.value; switchWorkspace(); };
$("#ws-form").onsubmit = async (e) => {
  e.preventDefault();
  const w = await post("/api/workspaces", { name: $("#ws-name").value });
  $("#ws-name").value = "";
  loadWorkspaces(w.id);
};
$("#ws-delete").onclick = async () => {
  const name = $("#ws-select").selectedOptions[0]?.textContent;
  if (!confirm(`Delete workspace “${name}” and all its uploaded papers? This cannot be undone.`)) return;
  await api(wsPath(), { method: "DELETE" });
  try { localStorage.removeItem("ws"); } catch {}
  loadWorkspaces();
};

// ---- papers -----------------------------------------------------------------
async function loadPapers(selectNew = false) {
  const before = new Set(state.papers.map((p) => p.id));
  state.papers = await api(wsPath("/papers"));
  for (const p of state.papers) if (selectNew || !before.has(p.id)) state.selected.add(p.id);
  renderPapers();
  clearTimeout(state.poll);
  if (state.papers.some((p) => p.status === "queued" || p.status === "processing")) state.poll = setTimeout(() => loadPapers(), 1500);
}

function renderPapers() {
  $("#paper-count").textContent = `(${state.papers.length})`;
  $("#papers").innerHTML = state.papers.map((p) => `
    <li>
      <div class="ptitle">
        <input type="checkbox" data-id="${esc(p.id)}" ${state.selected.has(p.id) ? "checked" : ""} ${p.status !== "ready" ? "disabled" : ""} aria-label="Include in answers">
        <span title="${esc(p.filename)}">${esc(p.title || p.filename)}</span>
        <button class="icon danger" data-del="${esc(p.id)}" title="Delete paper">✕</button>
      </div>
      <div class="meta"><span>${esc(p.filename)}${p.n_pages ? ` · ${p.n_pages} pp` : ""}</span><span class="badge ${esc(p.status)}">${esc(p.status)}</span></div>
      ${p.error ? `<div class="err">${esc(p.error)}</div>` : ""}
      ${(p.warnings || []).map((w) => `<div class="warn">⚠ ${esc(w)}</div>`).join("")}
    </li>`).join("") || `<li class="muted">No papers yet. Upload 2–10 related PDFs.</li>`;
}

$("#papers").onclick = async (e) => {
  const cb = e.target.closest("input[type=checkbox]");
  if (cb) { cb.checked ? state.selected.add(cb.dataset.id) : state.selected.delete(cb.dataset.id); return; }
  const del = e.target.closest("[data-del]");
  if (del && confirm("Delete this paper, its passages and summary?")) {
    await api(wsPath(`/papers/${del.dataset.del}`), { method: "DELETE" });
    state.selected.delete(del.dataset.del);
    loadPapers();
  }
};
$("#sel-all").onclick = () => { state.papers.forEach((p) => p.status === "ready" && state.selected.add(p.id)); renderPapers(); };
$("#sel-none").onclick = () => { state.selected.clear(); renderPapers(); };

async function upload(files) {
  if (!files.length) return;
  const fd = new FormData();
  [...files].forEach((f) => fd.append("files", f));
  $("#upload-msg").textContent = "Uploading…";
  try {
    const r = await api(wsPath("/papers"), { method: "POST", body: fd });
    $("#upload-msg").textContent = r.errors.join("; ");
  } catch (err) { $("#upload-msg").textContent = err.message; }
  loadPapers();
}
$("#file-input").onchange = (e) => { upload(e.target.files); e.target.value = ""; };
const drop = $("#drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); upload(e.dataTransfer.files); };

// ---- tabs -------------------------------------------------------------------
document.querySelectorAll(".tabs button").forEach((b) => (b.onclick = () => {
  document.querySelectorAll(".tabs button, .tab").forEach((x) => x.classList.remove("active"));
  b.classList.add("active");
  $(`#tab-${b.dataset.tab}`).classList.add("active");
  if (b.dataset.tab === "summaries") loadSummaries();
}));

// ---- evidence viewer -------------------------------------------------------------
function citeChip(chunkId, page, label) {
  return `<button class="cite" data-chunk="${esc(chunkId)}" title="Open the passage on page ${esc(page)}">${esc(label)} · p.${esc(page)}</button>`;
}
document.addEventListener("click", (e) => {
  const c = e.target.closest(".cite");
  if (c) openEvidence(c.dataset.chunk);
});
async function openEvidence(chunkId) {
  document.querySelector(".layout").classList.add("ev-open");
  const body = $("#ev-body");
  body.innerHTML = `<p class="spinner">Loading passage…</p>`;
  try {
    const c = await api(wsPath(`/chunks/${chunkId}`));
    body.innerHTML = `
      <p><b>${esc(c.paper_title)}</b><br><span class="muted">Page ${esc(c.page)} of ${esc(c.n_pages)} · section: ${esc(c.section)}</span></p>
      <p><a href="${wsPath(`/papers/${c.paper_id}/file`)}#page=${esc(c.page)}" target="_blank" rel="noopener">Open original PDF at page ${esc(c.page)} ↗</a></p>
      <span class="label">Cited passage</span><blockquote>${esc(c.text)}</blockquote>
      <span class="label">Highlighted on the page</span>
      <img alt="Page ${esc(c.page)} with the passage highlighted" src="${wsPath(`/chunks/${chunkId}/page.png`)}">`;
  } catch (err) { body.innerHTML = `<div class="err">${esc(err.message)}</div>`; }
}
function closeEvidence() { document.querySelector(".layout").classList.remove("ev-open"); }
$("#ev-close").onclick = closeEvidence;

// ---- ask -------------------------------------------------------------------
$("#ask-form").onsubmit = async (e) => {
  e.preventDefault();
  const question = $("#question").value.trim();
  const ids = selectedIds();
  if (!ids.length) return alert("Select at least one processed paper.");
  const card = document.createElement("div");
  card.className = "card";
  card.innerHTML = `<div class="q">${esc(question)}</div><p class="spinner">Searching ${ids.length} paper(s) and drafting a cited answer…</p>`;
  $("#answers").prepend(card);
  $("#ask-btn").disabled = true;
  try { renderAnswer(card, question, await post(wsPath("/ask"), { question, paper_ids: ids })); }
  catch (err) { card.innerHTML += `<div class="err">${esc(err.message)}</div>`; }
  finally { $("#ask-btn").disabled = false; card.querySelector(".spinner")?.remove(); }
};
$("#question").onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); } };

function renderAnswer(card, question, r) {
  const bySid = Object.fromEntries((r.sources || []).map((s) => [s.sid, s]));
  const labels = { answered: "Answer with citations", not_found: "Not found in the uploaded papers", unverified: "Unverified answer", extractive: "Extractive mode" };
  let html = `<div class="q">${esc(question)}</div><div class="status ${esc(r.status)}">${esc(labels[r.status] || r.status)}</div>`;
  if (r.status === "not_found") html += `<p><b>${esc(r.answer)}</b></p>`;
  else if (r.status === "extractive") html += `<p>${esc(r.answer)}</p>`;
  if (r.note) html += `<p class="note">${esc(r.note)}</p>`;
  if (r.sentences?.length) {
    html += r.status === "extractive"
      ? r.sentences.map((s) => `<div class="src">${esc(s.text)} ${s.citations.map((c) => bySid[c] ? citeChip(bySid[c].chunk_id, bySid[c].page, `${c} ${short(bySid[c].paper_title)}`) : "").join("")}</div>`).join("")
      : "<p>" + r.sentences.map((s) => `<span class="sent ${esc(s.support)}" title="${esc(s.support)}${s.score != null ? ` (similarity ${s.score})` : ""}${s.reason ? `: ${esc(s.reason)}` : ""}">${esc(s.text)}</span>${s.citations.map((c) => bySid[c] ? citeChip(bySid[c].chunk_id, bySid[c].page, c) : "").join("")}`).join(" ") + "</p>";
  }
  if (r.coverage) {
    const c = r.coverage;
    html += `<div class="coverage">${c.cited}/${c.sentences} sentences cited · ${c.supported}/${c.cited} citations judged supported` +
      (c.invalid_citations_removed?.length ? ` · removed invalid citation ids: ${esc(c.invalid_citations_removed.join(", "))}` : "") + `</div>`;
  }
  if (r.sources?.length && r.status !== "extractive") {
    html += `<details class="srcs" ${r.status === "not_found" ? "open" : ""}><summary>${r.status === "not_found" ? "Closest passages (for checking)" : "Sources used"}</summary>` +
      r.sources.map((s) => `<div class="src">${citeChip(s.chunk_id, s.page, s.sid)} <b>${esc(short(s.paper_title, 60))}</b> <span class="muted">§ ${esc(s.section)} · relevance ${esc(s.score)}</span><br>${esc(s.text.slice(0, 280))}…</div>`).join("") + `</details>`;
  }
  card.innerHTML = html;
}
const short = (t, n = 28) => (t && t.length > n ? t.slice(0, n - 1) + "…" : t || "");

// ---- summaries ---------------------------------------------------------------
function fieldHtml(f, evidence) {
  if (!f || f.status === "not_reported" || f.status === "dropped_uncited") {
    return `<span class="nr">Not reported</span>${f?.status === "dropped_uncited" ? ` <span class="sup uncited" title="${esc(f.dropped_text)}">model text dropped: no citation</span>` : ""}`;
  }
  const chips = f.sources.map((cid) => (evidence[cid] ? citeChip(cid, evidence[cid].page, "src") : "")).join("");
  const badge = f.status === "weak" ? ` <span class="sup weak" title="${esc(f.reason || "")}">weak support</span>` : f.status === "verbatim" ? ` <span class="sup weak">verbatim passage</span>` : "";
  return `${esc(f.text)} ${chips}${badge}`;
}
async function loadSummaries(force = false) {
  const box = $("#summaries");
  const ready = state.papers.filter((p) => p.status === "ready" && state.selected.has(p.id));
  if (!ready.length) { box.innerHTML = `<p class="muted">Select processed papers in the sidebar.</p>`; return; }
  box.innerHTML = "";
  const summarize = async (p) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<h3>${esc(p.title)}</h3><p class="spinner">Summarizing (first time can take a minute on a local model)…</p>`;
    box.append(card);
    try {
      const s = await post(wsPath(`/papers/${p.id}/summary`), { force });
      const L = { objective: "Research objective", method: "Method", dataset: "Dataset", results: "Results", limitations: "Limitations (author-stated)" };
      card.innerHTML = `<h3>${esc(s.title)}</h3>` + (s.mode === "extractive" ? `<p class="note">Extractive mode: best verbatim passage per field. ${esc(s.note || "")}</p>` : "") +
        Object.entries(L).map(([k, label]) => `<div class="kv"><b>${label}</b> ${fieldHtml(s.fields[k], s.evidence || {})}</div>`).join("") +
        `<button class="link" data-resum="${esc(p.id)}">regenerate</button>`;
    } catch (err) { card.innerHTML += `<div class="err">${esc(err.message)}</div>`; card.querySelector(".spinner")?.remove(); }
  };
  // Keep local-model requests bounded while allowing several papers to finish
  // in parallel instead of waiting for every paper in a long serial loop.
  for (let i = 0; i < ready.length; i += 3) {
    await Promise.all(ready.slice(i, i + 3).map(summarize));
  }
}
$("#summaries").onclick = async (e) => {
  const b = e.target.closest("[data-resum]");
  if (!b) return;
  b.textContent = "regenerating…";
  await post(wsPath(`/papers/${b.dataset.resum}/summary`), { force: true });
  loadSummaries();
};

// ---- compare -----------------------------------------------------------------
$("#compare-btn").onclick = async () => {
  const ids = selectedIds();
  if (ids.length < 2) return alert("Select at least two processed papers to compare.");
  const box = $("#compare");
  box.innerHTML = `<p class="spinner">Building the comparison (summarizes any paper not yet summarized)…</p>`;
  try {
    const c = await post(wsPath("/compare"), { paper_ids: ids });
    box.innerHTML = `<div class="caveat">⚠ ${esc(c.caveat)}</div><div class="cmp-wrap"><table class="cmp"><thead><tr><th>Field</th>` +
      c.papers.map((p) => `<th>${esc(p.title)}</th>`).join("") + `</tr></thead><tbody>` +
      c.rows.map((r) => `<tr><th>${esc(r.label)}</th>${r.cells.map((cell) => `<td>${fieldHtml(cell, c.evidence)}</td>`).join("")}</tr>`).join("") +
      `</tbody></table></div>`;
  } catch (err) { box.innerHTML = `<div class="err">${esc(err.message)}</div>`; }
};

// ---- gaps ----------------------------------------------------------------------
$("#gaps-btn").onclick = async () => {
  const ids = selectedIds();
  if (!ids.length) return alert("Select processed papers first.");
  const box = $("#gaps");
  box.innerHTML = `<p class="spinner">Reading summaries and limitation passages…</p>`;
  try {
    const g = await post(wsPath("/gaps"), { paper_ids: ids });
    state.lastGaps = g;
    box.innerHTML = (g.note ? `<p class="note">${esc(g.note)}</p>` : "") +
      (g.gaps.length ? g.gaps.map((x, i) => `
        <div class="card">
          <h3>Possible gap ${i + 1}</h3>
          <span class="label">Observation · author-reported</span>
          <div>${esc(x.observation)} ${x.evidence.map((e) => citeChip(e.chunk_id, e.page, short(e.paper_title, 20))).join("")}
            ${x.observation_support === "weak" ? `<span class="sup weak" title="${esc(x.observation_reason || "")}">weak support, check</span>` : ""}</div>
          <span class="label">Possible gap · assistant inference</span><div>${esc(x.possible_gap)}</div>
          <span class="label">Suggested next experiment</span><div>${esc(x.next_experiment)}</div>
          <div class="caveat">${esc(x.caveat)}</div>
        </div>`).join("") : `<p>No evidence-backed gaps were found in the selected papers.</p>`) +
      (g.dropped_without_evidence ? `<p class="note">${g.dropped_without_evidence} suggestion(s) dropped because they had no valid citation.</p>` : "");
  } catch (err) { box.innerHTML = `<div class="err">${esc(err.message)}</div>`; }
};

// ---- export --------------------------------------------------------------------
$("#export-btn").onclick = async () => {
  const ids = selectedIds();
  if (!ids.length) return alert("Select processed papers first.");
  $("#export-text").value = "Generating…";
  try {
    $("#export-text").value = await post(wsPath("/export"), { paper_ids: ids, gaps: state.lastGaps });
    $("#download-btn").disabled = false;
  } catch (err) { $("#export-text").value = "Error: " + err.message; }
};
$("#download-btn").onclick = () => {
  const blob = new Blob([$("#export-text").value], { type: "text/markdown" });
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "literature-review-draft.md" });
  a.click();
  URL.revokeObjectURL(a.href);
};

loadStatus().catch(() => ($("#llm-status").textContent = "status unavailable"));
loadWorkspaces();
