"""Token-based chunking with overlap, preserving page and section metadata.

Chunk sizes are measured with the embedding model's own tokenizer so that a
"512-token chunk" really is 512 model tokens. Note: bge-small has a 512-token
input window, so 1024-token chunks are truncated at embedding time (the full
text is still sent to the LLM). This trade-off is analysed in the report.
"""
from __future__ import annotations

import bisect
import os
import re
from dataclasses import dataclass
from functools import lru_cache

from .parsing import Page, detect_heading


@dataclass
class Chunk:
    index: int
    text: str
    page: int
    section: str | None
    n_tokens: int


@lru_cache(maxsize=1)
def _tokenizer():
    path = os.getenv("TOKENIZER_PATH", "/models/tokenizer.json")
    if os.path.exists(path):
        from tokenizers import Tokenizer

        return Tokenizer.from_file(path)
    return None


def _token_offsets(text: str) -> list[tuple[int, int]]:
    tok = _tokenizer()
    if tok is not None:
        enc = tok.encode(text, add_special_tokens=False)
        return [o for o in enc.offsets if o[1] > o[0]]
    # Fallback (tests / CI): whitespace + punctuation tokens
    return [(m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text)]


def chunk_pages(pages: list[Page], chunk_size: int = 512, overlap: float = 0.1) -> list[Chunk]:
    if chunk_size < 16:
        raise ValueError("chunk_size too small")
    overlap_tokens = int(round(chunk_size * overlap)) if overlap < 1 else int(overlap)
    step = max(1, chunk_size - overlap_tokens)

    # Build one document string, remembering where each page and section starts.
    parts, page_starts, page_nums, sec_starts, sec_names = [], [], [], [], []
    pos = 0
    for p in pages:
        page_starts.append(pos)
        page_nums.append(p.number)
        for line in p.text.split("\n"):
            h = detect_heading(line)
            if h:
                sec_starts.append(pos)
                sec_names.append(h)
            parts.append(line + "\n")
            pos += len(line) + 1
        parts.append("\n")
        pos += 1
    full = "".join(parts)
    offsets = _token_offsets(full)
    if not offsets:
        return []

    chunks: list[Chunk] = []
    i = 0
    while i < len(offsets):
        j = min(i + chunk_size, len(offsets))
        start_char, end_char = offsets[i][0], offsets[j - 1][1]
        text = re.sub(r"\n{2,}", "\n", full[start_char:end_char]).strip()
        pi = bisect.bisect_right(page_starts, start_char) - 1
        si = bisect.bisect_right(sec_starts, start_char) - 1
        if text:
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=text,
                    page=page_nums[max(pi, 0)],
                    section=sec_names[si] if si >= 0 else None,
                    n_tokens=j - i,
                )
            )
        if j == len(offsets):
            break
        i += step
    return chunks
