# PaperLens: an evidence-based research assistant

Upload research PDFs, ask questions, and get answers you can **verify**. Every claim carries a citation that
opens the PDF page with the exact passage highlighted. PaperLens also writes structured summaries, side-by-side
comparisons, research-gap suggestions backed by evidence, and an editable literature-review draft.

**100% free.** Everything runs on your own computer, with no paid API and no account. Your papers never leave your machine.

![Answer with clickable citation and highlighted evidence](docs/screenshots/03_evidence.png)

## Features

| | Feature | What it does |
|---|---|---|
| 📄 | **PDF upload & processing** | Up to 10 papers per workspace. Page-by-page extraction, section detection, and warnings for scanned or garbled pages |
| 💬 | **Question answering with citations** | Every sentence cites a passage (`S1 · p.3`). Clicking a citation opens the PDF page with the passage highlighted |
| ✅ | **Sentence-level verification** | Each sentence is labelled `supported`, `weak` or `uncited`. Fake citation IDs are removed, and numbers missing from the source are flagged |
| 🚫 | **Honest "Not found"** | If no passage is relevant, it answers *"Not found in the uploaded papers"* instead of guessing |
| ⚠️ | **False-premise detection** | "EarlyBird uses a transformer…?" → "The papers do not support that assumption… it uses a 4-layer LSTM" |
| 📋 | **Structured summaries** | Objective, method, dataset, results and author-stated limitations. Any field without a citation shows "Not reported" |
| 📊 | **Paper comparison** | Side-by-side table with evidence in every cell. Papers are listed, not ranked, when settings differ |
| 🔬 | **Research-gap suggestions** | Observation + citations → possible gap → next experiment → caveat. Suggestions without evidence are dropped |
| 📝 | **Literature-review export** | Editable Markdown draft with `[reference, page]` citations |
| 🛡️ | **Prompt-injection defence** | Instruction-like text inside PDFs is detected, hidden from the AI, and flagged to the user |
| 🔒 | **Privacy** | Runs locally, with isolated workspaces and full deletion |
| 🧪 | **Tests & evaluation** | 20 offline tests, plus a reproducible evaluation that compares dense, BM25 and hybrid retrieval |

### Screenshots

| Cited answer | "Not found" and false premise |
|---|---|
| ![](docs/screenshots/02_answer.png) | ![](docs/screenshots/05_false_premise.png) |
| **Comparison table** | **Research gaps** |
| ![](docs/screenshots/07_compare.png) | ![](docs/screenshots/08_gaps.png) |
| **Structured summaries** | **Literature-review export** |
| ![](docs/screenshots/06_summaries.png) | ![](docs/screenshots/09_export.png) |

The screenshots show three **fictional** demo papers (`scripts/make_sample_papers.py`). To regenerate them, run
`pip install playwright` and then `python scripts/take_screenshots.py` while the app is running.

| Part | Free choice | Paid option it replaces |
|---|---|---|
| LLM | [Ollama](https://ollama.com) + `gemma3:4b` (4B, local) | OpenAI / Claude API |
| Embeddings | `fastembed` + `BAAI/bge-small-en-v1.5` (ONNX, CPU) | OpenAI embeddings |
| Vector store | SQLite + numpy | Pinecone, etc. |
| Keyword search | BM25 (`rank-bm25`) | Elasticsearch |
| PDF parsing | PyMuPDF | Paid parsing APIs |

## Setup (about 10 minutes)

Requirements: Python 3.10+, about 3 GB of free disk space, and 8 GB of RAM recommended.

1. Install Ollama from https://ollama.com and pull the model:
   ```bash
   ollama pull gemma3:4b
   ```
2. Install PaperLens:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
3. Run it, then open http://127.0.0.1:8000:
   ```bash
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   On first use, the embedding model (~70 MB) downloads once from Hugging Face.

Want to try it quickly? Run `python scripts/make_sample_papers.py`, then upload the PDFs in `sample_papers/`. These are
three **fictional** demo papers; one hides a prompt-injection sentence, as a security test.

### Other free options
* **No LLM at all:** set `PAPERLENS_LLM=none`. Q&A then returns the most relevant passages word for word, with citations.
* **Weak computer:** use a free hosted API that speaks the OpenAI format, for example Groq's free tier. Note that your papers' text is then sent to that provider.
  ```bash
  set PAPERLENS_LLM=openai
  set OPENAI_API_KEY=your-key            # never commit this
  set OPENAI_BASE_URL=https://api.groq.com/openai/v1
  set OPENAI_MODEL=llama-3.1-8b-instant
  ```
* **Better answers:** pull a bigger free model (`ollama pull qwen2.5:7b`) and set `OLLAMA_MODEL=qwen2.5:7b`.

## How it works

1. **Ingest:** text is extracted page by page. Section headings are detected, and chunks never cross a page, so each
   citation points to exactly one page. Each chunk keeps the coordinates of its text boxes (used for highlighting) and
   is embedded together with its paper title and section ("context-preserving chunks"). The system warns about poor
   extraction (scanned pages, broken fonts) and about instruction-like text.
2. **Retrieve:** dense embeddings and BM25 are combined with Reciprocal Rank Fusion. Search is always limited to one
   workspace and the selected papers, and the References section is excluded.
3. **Answer:** the LLM sees numbered passages (`S1…Sn`) and must cite them. Then every sentence is checked:
   * `supported`: close to a sentence in the cited passage, and every number appears in that passage
   * `weak`: low similarity, or a number missing from the cited passage (a common hallucination)
   * `uncited`: no valid citation. Citation IDs that don't exist are removed and reported.
   * If no passage is relevant (cosine < 0.6), the answer is **"Not found in the uploaded papers"**, and the LLM is never called.
4. **Summaries / comparison:** five fields (objective, method, dataset, results, author-stated limitations). Any field
   without a valid citation becomes **"Not reported"**; the model's text is dropped, never shown. Papers are listed, not
   ranked, with a warning that results are only comparable when settings match.
5. **Gaps:** each suggestion has an observation (with citations), the possible gap (labelled as the assistant's
   inference), a next experiment, and a caveat. Suggestions without valid evidence are dropped.
6. **Prompt-injection defence:** PDF text is treated as data. Passages are HTML-escaped inside `<passage>` tags, and
   instruction-like sentences are **removed before the LLM sees them** and before embedding (so they can never "support" a
   claim). The paper also shows a warning.

## Tests and evaluation

```bash
python -m pytest -q tests
```
The 20 offline tests use a fake embedder and LLM, so they run in a few seconds. They cover extraction, the upload
limits, workspace isolation, deletion, highlight rendering, paper filtering, citation checks, missing evidence,
extractive mode, dropping uncited fields and gaps, export, and prompt injection.

```bash
python eval/run_eval.py --split dev
python eval/run_eval.py --split heldout
```
This runs the fixed test set (`eval/testset.json`) against the real models. It compares **dense vs BM25 vs hybrid**
retrieval and writes JSON and CSV files to `eval/results/`. Fill in the `manual_verdict` column by hand: the automatic
checks are only a first pass. See [EVALUATION.md](EVALUATION.md) for measured results and known limitations.

## Privacy and reliability
* The server binds to `127.0.0.1` only. API keys are read only from environment variables.
* Each workspace is isolated, and every query is filtered by workspace in SQL (this is tested).
* Deleting a paper removes its file, passages and summary. Deleting a workspace removes everything in it.
* Uploads: PDF only (magic-byte check), 50 MB maximum, 10 papers per workspace, and files are stored under random names.

## Project layout
```
app/main.py            API routes, upload processing
app/pdf_processing.py  extraction, headings, chunking, quality warnings, highlight rendering
app/retrieval.py       hybrid dense + BM25 search (RRF), per-paper diversification
app/grounding.py       passage formatting, injection redaction, citation verification
app/qa.py              grounded question answering
app/research.py        summaries, comparison, gaps, Markdown export
app/llm.py             Ollama / OpenAI-compatible / none
app/static/            single-page UI (no build step)
eval/                  test set + evaluation runner
tests/                 offline unit and API tests
```

## License

[MIT](LICENSE): free to use, modify and share.
