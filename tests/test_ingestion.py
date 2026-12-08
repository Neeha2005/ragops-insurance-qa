import pytest

from ingestion.chunking import chunk_pages
from ingestion.parsing import InvalidDocument, Page, clean_text, detect_heading, load_document


def pages():
    body = " ".join(f"word{i}" for i in range(300))
    return [Page(1, "SECTION 1 - LOSS OR DAMAGE\n" + body, "text"), Page(2, "GENERAL EXCEPTIONS\n" + body, "ocr")]


def test_chunk_sizes_and_overlap():
    ch = chunk_pages(pages(), chunk_size=100, overlap=0.2)
    assert all(c.n_tokens <= 100 for c in ch)
    # with 20% overlap, consecutive chunks share text
    a, b = ch[0].text.split(), ch[1].text.split()
    assert set(a[-10:]) & set(b[:30])


def test_no_overlap_partitions_tokens():
    ch = chunk_pages(pages(), chunk_size=100, overlap=0.0)
    import re

    total = sum(c.n_tokens for c in ch)
    assert total == len(re.findall(r"\w+|[^\w\s]", " ".join(p.text for p in pages())))


def test_page_and_section_metadata():
    ch = chunk_pages(pages(), chunk_size=64, overlap=0.1)
    assert ch[0].page == 1 and ch[0].section.startswith("Section 1")
    assert ch[-1].page == 2 and ch[-1].section == "General Exceptions"


def test_heading_detection():
    assert detect_heading("GENERAL EXCEPTIONS")
    assert detect_heading("Exclusions - Personal Accident:")
    assert not detect_heading("The Company will indemnify the insured against loss.")


def test_clean_text_removes_watermark_and_hyphenation():
    t = clean_text("cover-\nage This PDF document was edited with Icecream PDF Editor. Upgrade to PRO to remove watermark.")
    assert "coverage" in t and "Icecream" not in t


def test_invalid_documents(tmp_path):
    bad = tmp_path / "x.exe"
    bad.write_bytes(b"MZ")
    with pytest.raises(InvalidDocument):
        load_document(str(bad))
    empty = tmp_path / "e.txt"
    empty.write_text("")
    with pytest.raises(InvalidDocument):
        load_document(str(empty))
    corrupt = tmp_path / "c.pdf"
    corrupt.write_bytes(b"%PDF-1.4 nope")
    with pytest.raises(InvalidDocument):
        load_document(str(corrupt))
