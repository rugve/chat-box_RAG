"""Checks the 50 evaluation questions themselves, so a failing evaluation means the app
is wrong and not the test data."""

import re
from collections import Counter

import evaluate
import make_sample_pdf


def page_text(filename, page):
    return make_sample_pdf.DOCS[filename][page - 1].lower()


def all_text():
    return " ".join(p.lower() for pages in make_sample_pdf.DOCS.values() for p in pages)


def test_there_are_50_questions_in_the_expected_mix():
    counts = Counter(c["kind"] for c in evaluate.CASES)
    assert len(evaluate.CASES) == 50
    assert counts == {"answerable": 35, "related_but_missing": 9, "unrelated": 6}


def test_questions_are_unique():
    questions = [c["question"] for c in evaluate.CASES]
    assert len(set(questions)) == len(questions)


def test_every_expected_fact_really_is_on_the_expected_page():
    for case in evaluate.CASES:
        if case["kind"] != "answerable":
            continue
        text = page_text(case["file"], case["page"])
        options = [o.strip().lower() for o in case["keyword"].split("|")]
        assert any(o in text for o in options), f"{case['question']} -> {case['keyword']} not on page"


def test_unanswerable_questions_use_words_the_pdfs_never_mention():
    text = all_text()
    for word in ["maternity", "stock", "dress", "warranty", "colors", "price", "cafe", "taxi",
                 "wi-fi", "australia", "football", "romeo", "bitcoin", "sourdough", "gold"]:
        assert word not in text, f"'{word}' appears in the sample PDFs"


def test_keyword_check_ignores_citation_markers():
    assert not evaluate.keyword_found("Maybe soon [S3].", "3")
    assert evaluate.keyword_found("Up to 3 days a week [S1].", "3 days|three days")
    assert evaluate.keyword_found("Three days.", "3 days|three days")


def test_sample_pdfs_fit_in_one_chunk_per_page(pdf_bytes):
    import pdf_processor

    for name, pages in make_sample_pdf.DOCS.items():
        doc = pdf_processor.process_pdf(name, pdf_bytes(pages))
        assert doc.page_count == len(pages) and len(doc.chunks) == len(pages)
        assert [c.page for c in doc.chunks] == list(range(1, len(pages) + 1))


# ---- the scoring rules in evaluate.run_case, using a stand-in AI ----
import pytest  # noqa: E402

import config  # noqa: E402
import llm_service  # noqa: E402


@pytest.fixture(scope="module")
def eval_store():
    return evaluate.build_store(offline=True)


@pytest.fixture
def eval_settings(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    return config.get_settings()


def case(kind_text):
    return next(c for c in evaluate.CASES if c["question"].startswith(kind_text))


def label_of(store, settings, question, filename, page):
    hits = store.search(question, k=config.TOP_K, min_score=settings.min_relevance)
    for i, h in enumerate(hits, start=1):
        if h.chunk.doc_name == filename and h.chunk.page == page:
            return i
    raise AssertionError("expected page not retrieved")


def test_answerable_passes_with_right_fact_and_right_citation(monkeypatch, eval_store, eval_settings):
    c = case("How many days of paid vacation")
    n = label_of(eval_store, eval_settings, c["question"], c["file"], c["page"])
    monkeypatch.setattr(llm_service, "_call_llm", lambda s, p, st: f"25 days of paid vacation [S{n}].")
    passed, retrieval_ok, answer_ok, _ = evaluate.run_case(c, eval_store, eval_settings, with_llm=True)
    assert passed and retrieval_ok and answer_ok


def test_answerable_fails_without_a_citation(monkeypatch, eval_store, eval_settings):
    c = case("How many days of paid vacation")
    monkeypatch.setattr(llm_service, "_call_llm", lambda s, p, st: "25 days of paid vacation.")
    passed, _, answer_ok, _ = evaluate.run_case(c, eval_store, eval_settings, with_llm=True)
    assert not passed and not answer_ok


def test_answerable_fails_with_wrong_fact(monkeypatch, eval_store, eval_settings):
    c = case("How many days of paid vacation")
    n = label_of(eval_store, eval_settings, c["question"], c["file"], c["page"])
    monkeypatch.setattr(llm_service, "_call_llm", lambda s, p, st: f"30 days [S{n}].")
    passed, _, _, _ = evaluate.run_case(c, eval_store, eval_settings, with_llm=True)
    assert not passed


def test_missing_info_question_passes_only_if_bot_says_not_found(monkeypatch, eval_store, eval_settings):
    c = case("What is the warranty period")
    monkeypatch.setattr(llm_service, "_call_llm", lambda s, p, st: "NOT_FOUND")
    assert evaluate.run_case(c, eval_store, eval_settings, with_llm=True)[0] is True
    monkeypatch.setattr(llm_service, "_call_llm", lambda s, p, st: "Two years [S1].")
    assert evaluate.run_case(c, eval_store, eval_settings, with_llm=True)[0] is False


def test_missing_info_question_is_skipped_without_the_ai(eval_store, eval_settings):
    c = case("What is the warranty period")
    assert evaluate.run_case(c, eval_store, eval_settings, with_llm=False)[0] is None


def test_rate_limit_is_retried(monkeypatch, eval_store, eval_settings):
    calls = {"n": 0}

    def flaky(s, p, st):
        calls["n"] += 1
        if calls["n"] == 1:
            raise llm_service.LLMError("Gemini rate limit or free daily quota reached.")
        return "NOT_FOUND"

    monkeypatch.setattr(llm_service, "_call_llm", flaky)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)
    hits = eval_store.search("warranty period of the Aurora kettle", k=5)
    answer = evaluate.ask("warranty period of the Aurora kettle", hits, eval_settings)
    assert not answer.found and calls["n"] == 2
