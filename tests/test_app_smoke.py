from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


APP = Path(__file__).resolve().parent.parent / "app.py"


def test_app_starts_and_shows_upload_prompt():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert any("Upload one or more PDFs" in i.value for i in at.info)
    assert at.chat_input[0].disabled  # can't chat before uploading something



class FakeUpload:
    """Stands in for Streamlit's uploaded-file object."""

    def __init__(self, name, data):
        self.name, self._data, self.size = name, data, len(data)

    def getvalue(self):
        return self._data


def _app_with_upload(monkeypatch, reply, uploads=None):
    """Start the app with a stubbed AI and PDFs 'uploaded' through the real processing path."""
    import llm_service
    import streamlit as st
    from conftest import make_pdf_bytes

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")  # no model download in tests
    monkeypatch.setattr(llm_service, "_call_llm", lambda system, prompt, s: reply)
    if uploads is None:
        uploads = [FakeUpload("bread.pdf", make_pdf_bytes(["Sourdough bread needs flour, water and salt. " * 5]))]
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: uploads)
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_upload_is_processed_and_listed(monkeypatch):
    at = _app_with_upload(monkeypatch, "x")
    assert not at.exception
    assert any("bread.pdf" in md.value and "1 pages" in md.value for md in at.sidebar.markdown)
    assert not at.chat_input[0].disabled


def test_bad_upload_shows_error_and_keeps_chat_disabled(monkeypatch):
    bad = [FakeUpload("broken.pdf", b"not a pdf at all")]
    at = _app_with_upload(monkeypatch, "x", uploads=bad)
    assert not at.exception
    assert any("doesn't look like a PDF" in e.value for e in at.sidebar.error)
    assert at.chat_input[0].disabled


def test_chat_flow_shows_answer_and_sources(monkeypatch):
    at = _app_with_upload(monkeypatch, "You need flour, water and salt [S1].")
    at.chat_input[0].set_value("what does sourdough bread need").run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert any("flour, water and salt" in md.value for md in at.chat_message[1].markdown)
    assert any("Sources" in e.label for e in at.expander)


def test_unsupported_question_says_not_found_without_sources(monkeypatch):
    at = _app_with_upload(monkeypatch, "NOT_FOUND")
    at.chat_input[0].set_value("what does sourdough bread need").run()
    assert any("don't contain enough information" in md.value for md in at.chat_message[1].markdown)
    assert not at.expander


def test_missing_api_key_shows_friendly_error(monkeypatch):
    at = _app_with_upload(monkeypatch, "x")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    at.chat_input[0].set_value("what does sourdough bread need").run()
    assert any("No API key found" in e.value for e in at.error)


def test_clear_chat_button_empties_history(monkeypatch):
    at = _app_with_upload(monkeypatch, "Flour [S1].")
    at.chat_input[0].set_value("what does sourdough bread need").run()
    assert len(at.chat_message) == 2
    next(b for b in at.sidebar.button if "Clear chat" in b.label).click().run()
    assert len(at.chat_message) == 0


def test_multiple_pdfs_listed_and_removable(monkeypatch):
    from conftest import make_pdf_bytes

    uploads = [
        FakeUpload("bread.pdf", make_pdf_bytes(["Sourdough bread needs flour, water and salt. " * 5])),
        FakeUpload("space.pdf", make_pdf_bytes(["The Voyager probe travels through interstellar space. " * 5])),
    ]
    at = _app_with_upload(monkeypatch, "Flour [S1].", uploads=uploads)
    text = " ".join(md.value for md in at.sidebar.markdown)
    assert "bread.pdf" in text and "space.pdf" in text
    assert any("2 document(s)" in c.value for c in at.sidebar.caption)

    next(b for b in at.sidebar.button if b.key == "rm_bread.pdf").click().run()
    text = " ".join(md.value for md in at.sidebar.markdown)
    assert "bread.pdf" not in text and "space.pdf" in text  # removed, and not silently re-added
    assert any("1 document(s)" in c.value for c in at.sidebar.caption)
