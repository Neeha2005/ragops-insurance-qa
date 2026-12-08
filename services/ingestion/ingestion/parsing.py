"""Document loading, OCR fallback, cleaning and section detection.

3 of the 5 UBL policy wordings (Motor, Home, Personal Accident) are scanned
images with no text layer, so pages with too little extractable text are
rendered and OCR'd with Tesseract.
"""
from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass

log = logging.getLogger("ingestion.parsing")

OCR_MIN_CHARS = int(os.getenv("OCR_MIN_CHARS", "80"))
OCR_DPI = int(os.getenv("OCR_DPI", "300"))
OCR_ENABLED = os.getenv("OCR_ENABLED", "true").lower() == "true"


class InvalidDocument(Exception):
    """Raised for unreadable, empty or unsupported files."""


@dataclass
class Page:
    number: int  # 1-based
    text: str
    method: str  # text | ocr


_HEADING_RE = re.compile(
    r"^(?:(?:SECTION|PART|CHAPTER)\s+[IVX\d]+\b.*|[A-Z][A-Z0-9 &/,()\-–'’]{3,80}:?|"
    r"(?:\d{1,2}[.)]\s+)?(?:Exclusions?|Benefits?|Conditions?|Definitions?|General Exclusions|Claim[s]?\b.*|What It (?:Does Not )?Covers?\??)[^.]{0,60}:?)$"
)


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\uf0b7", "-").replace("\u2022", "-")
    # Footer watermark that appears on every page of one PDF
    text = re.sub(r"This PDF document was edited with Icecream PDF Editor\.?\s*Upgrade to PRO to remove watermark\.?", " ", text)
    # Re-join words hyphenated across line breaks
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Collapse spaces, keep newlines (they carry structure for section detection)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    # Drop OCR garbage lines: very short lines with few letters
    lines = []
    for ln in text.split("\n"):
        s = ln.strip()
        letters = sum(ch.isalpha() for ch in s)
        if s and len(s) <= 12 and letters < 3:
            continue
        lines.append(s)
    return "\n".join(lines).strip()


def detect_heading(line: str) -> str | None:
    s = line.strip().rstrip(":").strip()
    if 4 <= len(s) <= 90 and _HEADING_RE.match(line.strip()):
        letters = [c for c in s if c.isalpha()]
        if len(letters) >= 4:
            return s.title() if s.isupper() else s
    return None


def _ocr_page(page) -> str:
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=OCR_DPI)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang="eng", config="--psm 3")


def load_document(path: str) -> list[Page]:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md"):
        try:
            raw = open(path, encoding="utf-8").read()
        except UnicodeDecodeError as e:
            raise InvalidDocument(f"not valid UTF-8 text: {e}") from e
        if not raw.strip():
            raise InvalidDocument("empty text file")
        return [Page(1, clean_text(raw), "text")]
    if ext != ".pdf":
        raise InvalidDocument(f"unsupported file type: {ext or 'none'}")

    import pymupdf as fitz

    try:
        doc = fitz.open(path)
    except Exception as e:  # corrupt / not a PDF
        raise InvalidDocument(f"cannot open PDF: {e}") from e
    if doc.page_count == 0:
        raise InvalidDocument("PDF has no pages")
    pages: list[Page] = []
    for i, page in enumerate(doc, 1):
        text = page.get_text("text") or ""
        method = "text"
        if len(text.strip()) < OCR_MIN_CHARS and OCR_ENABLED:
            try:
                text = _ocr_page(page)
                method = "ocr"
            except Exception as e:  # noqa: BLE001
                log.warning("ocr failed", extra={"page": i, "error": str(e)[:200]})
        text = clean_text(text)
        if text:
            pages.append(Page(i, text, method))
    if not pages:
        raise InvalidDocument("no extractable text (even after OCR)")
    return pages
