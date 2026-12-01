"""Reads PDFs and cuts them into chunks. Every chunk keeps its file name and page number
so we can cite it later."""

import re
from dataclasses import dataclass, field

import pymupdf

import config


class PDFProcessingError(Exception):
    """Something is wrong with the PDF and the message says what to do about it."""


@dataclass
class Chunk:
    doc_name: str
    page: int       # starts at 1
    text: str


@dataclass
class ProcessedDocument:
    name: str
    page_count: int
    pages_with_text: int
    chunks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def clean_text(text):
    # pdfs are full of random line breaks, squash all whitespace into single spaces
    return re.sub(r"\s+", " ", text).strip()


def split_text(text, size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    if size <= overlap:
        raise ValueError("chunk size has to be bigger than the overlap")

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # try not to cut a word in half
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)  # the max() makes sure we always move forward
    return pieces


def _read_page(page, use_ocr):
    text = clean_text(page.get_text("text"))
    if text or not use_ocr:
        return text
    # no text on this page, try ocr (needs tesseract installed on the machine)
    try:
        ocr_page = page.get_textpage_ocr(language="eng", dpi=200, full=True)
        return clean_text(page.get_text("text", textpage=ocr_page))
    except Exception as e:
        raise PDFProcessingError(
            "OCR is turned on (ENABLE_OCR=true) but it failed. Tesseract is probably not "
            f"installed. Details: {e}"
        ) from e


def process_pdf(name, data, use_ocr=False):
    if not data:
        raise PDFProcessingError(f"'{name}' is empty (0 bytes).")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise PDFProcessingError(f"'{name}' is bigger than {config.MAX_FILE_MB} MB.")
    if not data.lstrip()[:1024].startswith(b"%PDF"):
        raise PDFProcessingError(f"'{name}' doesn't look like a PDF file.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        raise PDFProcessingError(
            f"'{name}' couldn't be opened, it may be corrupted. Try re-saving or re-exporting it."
        ) from e

    with doc:
        if doc.needs_pass:
            raise PDFProcessingError(f"'{name}' is password-protected. Remove the password first.")
        if doc.page_count == 0:
            raise PDFProcessingError(f"'{name}' has no pages.")
        if doc.page_count > config.MAX_PAGES:
            raise PDFProcessingError(
                f"'{name}' has {doc.page_count} pages, the limit is {config.MAX_PAGES}. "
                "Split it into smaller files."
            )

        result = ProcessedDocument(name=name, page_count=doc.page_count, pages_with_text=0)
        for number, page in enumerate(doc, start=1):
            text = _read_page(page, use_ocr)
            if not text:
                continue
            result.pages_with_text += 1
            for piece in split_text(text):
                result.chunks.append(Chunk(doc_name=name, page=number, text=piece))

    total_chars = sum(len(c.text) for c in result.chunks)
    if total_chars < config.MIN_TEXT_CHARS:
        raise PDFProcessingError(
            f"'{name}' has almost no readable text, so it's probably a scanned document. Either run it "
            "through the free 'ocrmypdf' tool first, or install Tesseract and set "
            "ENABLE_OCR=true in .env."
        )

    empty_pages = result.page_count - result.pages_with_text
    if empty_pages:
        result.warnings.append(
            f"{empty_pages} of {result.page_count} pages had no readable text and were skipped."
        )
    return result
