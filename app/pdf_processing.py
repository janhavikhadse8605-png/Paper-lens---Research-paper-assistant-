"""PDF -> page-aware, section-aware chunks with bounding boxes.

Chunks never cross a page boundary, so every citation maps to exactly one page,
and the stored block rectangles let the viewer highlight the exact passage."""
import re
import statistics

import pymupdf as fitz

from . import config

KNOWN_SECTIONS = re.compile(
    r"^(\d+(\.\d+)*\.?\s+)?(abstract|introduction|background|related work|preliminaries|"
    r"method(s|ology)?|approach|proposed (method|approach)|model|experiments?|experimental (setup|results)|"
    r"evaluation|results?( and discussion)?|discussion|analysis|ablation( stud(y|ies))?|"
    r"limitations?|future work|conclusions?( and future work)?|acknowl?edge?ments?|references|bibliography|"
    r"appendix.*|datasets?|implementation details)\s*$", re.I)
NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+){0,2}|[IVX]+)\.?\s+[A-Z][A-Za-z0-9 ,:&\-]{2,60}$")
REFERENCE_SECTIONS = re.compile(r"references|bibliography", re.I)


class ExtractionError(Exception):
    pass


def _clean(text):
    text = text.replace("­", "")              # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)        # de-hyphenate line breaks
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def _is_heading(line_text, size, body_size, bold):
    t = line_text.strip()
    if not t or len(t) > 80 or t.endswith((".", ",", ";")) and not NUMBERED_HEADING.match(t):
        return False
    if KNOWN_SECTIONS.match(t):
        return True
    bigger = size >= body_size * 1.12
    return (bigger or bold) and bool(NUMBERED_HEADING.match(t))


def _page_blocks(page):
    """Yield (lines, rect, max_font_size, is_bold, first_line) for text blocks."""
    d = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for b in d["blocks"]:
        if b.get("type") != 0:
            continue
        lines, sizes, bold = [], [], True
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            lines.append("".join(s["text"] for s in ln["spans"]))
            sizes += [s["size"] for s in spans]
            bold = bold and all(s["flags"] & 16 or "Bold" in s["font"] for s in spans)
        if lines:
            yield lines, list(b["bbox"]), max(sizes), bold, lines[0].strip()


def assess_quality(page_texts):
    """Return human-readable warnings instead of silently using broken text."""
    warnings = []
    n = len(page_texts)
    if n == 0:
        return ["The PDF has no pages."]
    lens = [len(t) for t in page_texts]
    empty = sum(1 for l in lens if l < 100)
    if empty == n:
        warnings.append("No extractable text: this looks like a scanned/image PDF. OCR is not supported yet.")
    elif empty / n > 0.3:
        warnings.append(f"{empty} of {n} pages have almost no text (possibly scanned or image-only pages).")
    joined = "".join(page_texts)
    if joined:
        cid = joined.count("(cid:")
        if cid > 20:
            warnings.append("Font-encoding problems detected ('(cid:..)' glyphs); some text may be garbled.")
        letters = sum(ch.isalpha() for ch in joined)
        if letters / max(len(joined), 1) < 0.55:
            warnings.append("Low share of letters in extracted text; extraction may be poor (tables, symbols or encoding).")
    return warnings


def extract(path):
    """Return dict(title, n_pages, chunks, warnings)."""
    try:
        doc = fitz.open(path)
    except Exception as e:  # corrupt, encrypted, not a PDF
        raise ExtractionError(f"Could not open PDF: {e}") from e
    if doc.needs_pass:
        raise ExtractionError("PDF is password-protected.")
    with doc:
        pages = [list(_page_blocks(p)) for p in doc]
        page_texts = [" ".join(" ".join(b[0]) for b in blocks) for blocks in pages]
        warnings = assess_quality(page_texts)

        all_sizes = [b[2] for blocks in pages for b in blocks]
        body = statistics.median(all_sizes) if all_sizes else 10
        title = (doc.metadata or {}).get("title", "").strip()
        if (not title or len(title) < 6) and pages and pages[0]:
            biggest = max(pages[0][:8], key=lambda b: b[2])
            title = _clean("\n".join(biggest[0]))[:200]

        chunks, section = [], "Front matter"
        for pno, blocks in enumerate(pages, start=1):
            buf, rects = [], []

            def flush():
                text = _clean(" ".join(buf))
                if len(text) >= 40:
                    chunks.append({"page": pno, "section": section, "text": text, "bboxes": list(rects),
                                   "is_reference": bool(REFERENCE_SECTIONS.search(section))})
                buf.clear()
                rects.clear()

            for lines, rect, size, bold, first in blocks:
                text = "\n".join(lines)
                if _is_heading(first, size, body, bold):
                    flush()
                    section = re.sub(r"^(\d+(\.\d+)*|[IVX]+)\.?\s+", "", first).strip()[:80] or section
                    text = "\n".join(lines[1:]).strip()
                    if not text:
                        continue
                if sum(len(t) for t in buf) + len(text) > config.CHUNK_MAX_CHARS and buf:
                    flush()
                buf.append(text)
                rects.append(rect)
                if sum(len(t) for t in buf) >= config.CHUNK_TARGET_CHARS:
                    flush()
            flush()

        # A chunk that is only the title adds nothing but ranks high for any question naming the paper.
        chunks = [c for c in chunks if c["text"].strip().lower() != title.strip().lower()]
        from .grounding import redact_injections
        flagged = sorted({c["page"] for c in chunks if redact_injections(c["text"])[1]})
        if flagged:
            warnings.append("Instruction-like text (possible prompt injection) found on page(s) "
                            f"{', '.join(map(str, flagged))}. It is hidden from the AI and never used as evidence.")
        if not chunks:
            warnings.append("No usable text chunks were produced.")
        return {"title": title or "Untitled", "n_pages": len(pages), "chunks": chunks, "warnings": warnings}


def render_highlight(path, page_no, rects, zoom=1.6):
    """PNG of one page with the cited passage highlighted."""
    with fitz.open(path) as doc:
        if not 1 <= page_no <= len(doc):
            raise ValueError("page out of range")
        page = doc[page_no - 1]
        for r in rects:
            annot = page.add_highlight_annot(fitz.Rect(r))
            annot.set_colors(stroke=(1, 0.85, 0.1))
            annot.update(opacity=0.45)
        return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
