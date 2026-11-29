"""Load unstructured documents (TXT, email, PDF) as text for LLM extraction."""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

from src.schemas import SourceFormat

_EMAIL_HEADER = re.compile(r"\A\s*(?:(?:From|To|Subject|Date|Cc):[^\n]*\n){2,}", re.IGNORECASE)


class EmptyDocument(ValueError):
    """No extractable text (e.g. a scanned PDF with no text layer)."""


def load_document(path: Path) -> tuple[str, SourceFormat]:
    """Return (text, source_format) for a TXT, email, or PDF file."""
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        fmt: SourceFormat = "pdf"
    else:
        text = path.read_text(errors="replace")
        fmt = "email" if _EMAIL_HEADER.match(text) else "txt"
    if not text.strip():
        raise EmptyDocument(f"{path.name} has no extractable text")
    return text, fmt


MIN_VISIBLE_PT = 3.0  # smaller than this can't be read on a printed or rendered page


def _is_white(color) -> bool:
    """pdfplumber colors: (g,) gray, (r, g, b), or (c, m, y, k); white is all-ones in gray
    and RGB and all-zeros in CMYK."""
    if not isinstance(color, (tuple, list)) or not color:
        return False
    values = [float(v) for v in color if isinstance(v, (int, float))]
    if len(values) != len(color):
        return False
    if len(values) == 4:
        return all(v <= 0.02 for v in values)
    return all(v >= 0.98 for v in values)


def hidden_text(path: Path) -> dict | None:
    """Text in a PDF that a person reading it wouldn't see: white, or too small to read.
    The model reads the text layer, so it sees exactly what the reader doesn't."""
    spans: list[dict] = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            current: dict | None = None
            for ch in page.chars:
                reasons = []
                if _is_white(ch.get("non_stroking_color")):
                    reasons.append("white")
                if float(ch.get("size") or 0) < MIN_VISIBLE_PT:
                    reasons.append(f"{float(ch.get('size') or 0):.1f}pt")
                if not reasons:
                    current = None
                    continue
                if current is None or abs(ch["top"] - current["top"]) > 1:
                    current = {"page": number, "top": ch["top"], "text": "", "why": set()}
                    spans.append(current)
                current["text"] += ch["text"]
                current["why"].update(reasons)
    spans = [s for s in spans if s["text"].strip()]
    if not spans:
        return None
    return {
        "text": " ".join(s["text"].strip() for s in spans)[:400],
        "pages": sorted({s["page"] for s in spans}),
        "why": sorted({w for s in spans for w in s["why"]}),
    }
