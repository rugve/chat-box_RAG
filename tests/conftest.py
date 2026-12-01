"""Shared test helpers. Tests use a tiny keyword embedder, so they need no
internet, no model download and no API key."""

import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pdf_processor  # noqa: E402
import vector_store  # noqa: E402


def make_pdf_bytes(pages: list) -> bytes:
    """Build a PDF in memory. An empty string makes a blank (no-text) page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def pdf_bytes():
    return make_pdf_bytes


@pytest.fixture
def store():
    return vector_store.VectorStore(vector_store.HashingEmbedder())


@pytest.fixture
def two_docs(store, pdf_bytes):
    """A store holding two documents about unrelated topics."""
    cooking = [
        "To bake sourdough bread you need flour, water, salt and an active starter. " * 3,
        "Let the dough rest for twelve hours at room temperature before baking in a hot oven. " * 3,
    ]
    space = [
        "The Voyager probe left the solar system and continues travelling through interstellar space. " * 3,
    ]
    for name, pages in (("bread.pdf", cooking), ("space.pdf", space)):
        store.add_document(pdf_processor.process_pdf(name, pdf_bytes(pages)))
    return store
