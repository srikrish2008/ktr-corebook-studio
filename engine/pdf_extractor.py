"""Strict Unit PDF text extraction & per-episode page-slice isolation."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from typing import List, Set, Tuple


@dataclass
class ExtractedPDF:
    filename: str
    page_count: int
    pages: List[str]
    full_text: str
    char_count: int
    word_count: int
    sha256: str


def _clean_page_text(text: str) -> str:
    """Normalize line endings and excessive blank lines while preserving math symbols."""
    if not text:
        return ""
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    out: List[str] = []
    blank_run = 0
    for ln in lines:
        if not ln.strip():
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(ln)
    return "\n".join(out).strip()


def extract_pdf_bytes(pdf_bytes: bytes, filename: str = "unit.pdf") -> ExtractedPDF:
    """Extract text strictly from the uploaded PDF bytes using PyMuPDF (fallback: pypdf)."""
    if not pdf_bytes:
        raise ValueError("Uploaded PDF is empty.")

    digest = hashlib.sha256(pdf_bytes).hexdigest()
    pages: List[str] = []

    try:
        import pymupdf

        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            for page in doc:
                raw = page.get_text("text", sort=True)
                pages.append(_clean_page_text(raw))
    except Exception:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        for page in reader.pages:
            raw = page.extract_text() or ""
            pages.append(_clean_page_text(raw))

    labeled_chunks = []
    for idx, page_text in enumerate(pages, start=1):
        if page_text:
            labeled_chunks.append(f"--- PDF PAGE {idx} ---\n{page_text}")
    full_text = "\n\n".join(labeled_chunks).strip()

    if len(full_text) < 40:
        raise ValueError(
            "Could not extract readable text from this PDF. "
            "It may be a scanned/image-only PDF — please upload a text-based Unit PDF."
        )

    return ExtractedPDF(
        filename=filename,
        page_count=len(pages),
        pages=pages,
        full_text=full_text,
        char_count=len(full_text),
        word_count=len(full_text.split()),
        sha256=digest,
    )


def parse_page_spec(pdf_pages_spec: str) -> Set[int]:
    """Parse page range specs like 'Pages 1-12', 'p. 13–28, 30', 'Page 5' -> set of 1-based page ints."""
    s = (pdf_pages_spec or "").strip()
    if not s or "full" in s.lower():
        return set()
    # Normalize en-dash / em-dash to hyphen
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("to", "-")
    pages: Set[int] = set()
    for m in re.finditer(r"(\d+)\s*(?:-\s*(\d+))?", s):
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else start
        if end < start:
            start, end = end, start
        if 1 <= start <= 2000 and end - start <= 500:
            pages.update(range(start, end + 1))
    return pages


def slice_pdf_pages(full_text: str, pdf_pages_spec: str) -> Tuple[str, List[int]]:
    """
    Extract ONLY the assigned page blocks for strict episode isolation.
    Returns (sliced_text, matched_page_numbers). Falls back to (full_text, []) if no markers match.
    """
    target_pages = parse_page_spec(pdf_pages_spec)
    if not target_pages or not full_text:
        return full_text, []

    page_re = re.compile(r"(--- PDF PAGE (\d+) ---)")
    parts = page_re.split(full_text)
    # parts layout: [preamble, header1, num1, body1, header2, num2, body2, ...]
    if len(parts) < 4:
        return full_text, []

    chunks: List[str] = []
    matched: List[int] = []
    i = 1
    while i + 2 < len(parts):
        header = parts[i]
        pnum = int(parts[i + 1])
        body = parts[i + 2].strip()
        if pnum in target_pages:
            chunks.append(f"{header}\n{body}" if body else header)
            matched.append(pnum)
        i += 3

    if not chunks:
        return full_text, []
    return "\n\n".join(chunks).strip(), sorted(matched)
