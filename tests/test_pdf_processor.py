import pytest

import pdf_processor
from pdf_processor import PDFProcessingError, process_pdf, split_text

LONG = "The quick brown fox jumps over the lazy dog. " * 10


def test_extracts_text_with_filename_and_page_numbers(pdf_bytes):
    doc = process_pdf("report.pdf", pdf_bytes([LONG, LONG + "Second page marker."]))
    assert doc.name == "report.pdf" and doc.page_count == 2 and doc.pages_with_text == 2
    assert {c.page for c in doc.chunks} == {1, 2}
    assert all(c.doc_name == "report.pdf" for c in doc.chunks)


def test_blank_pdf_is_rejected_with_ocr_hint(pdf_bytes):
    with pytest.raises(PDFProcessingError, match="scanned"):
        process_pdf("blank.pdf", pdf_bytes(["", ""]))


def test_partially_blank_pdf_gives_warning(pdf_bytes):
    doc = process_pdf("mixed.pdf", pdf_bytes([LONG, "", LONG]))
    assert doc.pages_with_text == 2
    assert any("1 of 3 pages" in w for w in doc.warnings)


def test_corrupted_pdf_is_rejected():
    with pytest.raises(PDFProcessingError):
        process_pdf("broken.pdf", b"%PDF-1.4 this is not really a pdf at all")


def test_non_pdf_and_empty_files_are_rejected():
    with pytest.raises(PDFProcessingError, match="doesn't look like a PDF"):
        process_pdf("notes.pdf", b"just some text")
    with pytest.raises(PDFProcessingError, match="empty"):
        process_pdf("zero.pdf", b"")


def test_page_limit(pdf_bytes, monkeypatch):
    monkeypatch.setattr(pdf_processor.config, "MAX_PAGES", 2)
    with pytest.raises(PDFProcessingError, match="limit"):
        process_pdf("big.pdf", pdf_bytes([LONG] * 3))


def test_chunks_overlap_and_respect_size():
    text = " ".join(f"word{i}" for i in range(600))
    chunks = split_text(text, size=300, overlap=60)
    assert len(chunks) > 3
    assert all(len(c) <= 300 for c in chunks)
    # neighbouring chunks share text (the overlap)
    assert any(w in chunks[1] for w in chunks[0].split()[-3:])


def test_split_text_terminates_on_text_without_spaces():
    chunks = split_text("x" * 5000, size=1000, overlap=200)
    assert len(chunks) >= 5 and all(len(c) <= 1000 for c in chunks)


def test_split_text_rejects_bad_settings():
    with pytest.raises(ValueError):
        split_text("hello", size=100, overlap=100)
