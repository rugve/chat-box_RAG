import pytest

import config
import llm_service
from llm_service import Answer, LLMError, generate_answer
from pdf_processor import Chunk
from vector_store import SearchHit


def settings(**overrides):
    base = dict(provider="gemini", gemini_api_key="test-key", groq_api_key="", gemini_model="m",
                groq_model="m", enable_ocr=False, embedding_backend="hashing", min_relevance=0.1)
    base.update(overrides)
    return config.Settings(**base)


def hits():
    return [
        SearchHit(Chunk("a.pdf", 3, "Vacation is 25 days per year."), 0.8),
        SearchHit(Chunk("b.pdf", 7, "Remote work is allowed 3 days a week."), 0.5),
    ]


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the real AI call. Tests set fake_llm.reply and read fake_llm.prompts."""
    class Fake:
        reply = "Employees get 25 days [S1]."
        prompts: list = []
        calls = 0

    def _call(system, prompt, s):
        Fake.calls += 1
        Fake.prompts.append(prompt)
        return Fake.reply

    Fake.prompts, Fake.calls = [], 0
    monkeypatch.setattr(llm_service, "_call_llm", _call)
    return Fake


def test_missing_api_key_gives_helpful_error():
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        generate_answer("q", hits(), [], settings(gemini_api_key=""))
    with pytest.raises(LLMError, match="GROQ_API_KEY"):
        generate_answer("q", hits(), [], settings(provider="groq"))


def test_placeholder_key_counts_as_missing():
    with pytest.raises(LLMError):
        generate_answer("q", hits(), [], settings(gemini_api_key="paste_your_gemini_key_here"))


def test_unknown_provider():
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER"):
        generate_answer("q", hits(), [], settings(provider="skynet"))


def test_answer_cites_only_real_sources(fake_llm):
    ans = generate_answer("vacation?", hits(), [], settings())
    assert ans.found and ans.cited
    assert [(s.doc_name, s.page) for s in ans.sources] == [("a.pdf", 3)]


def test_fabricated_citation_labels_are_ignored(fake_llm):
    fake_llm.reply = "Maybe 25 days [S1] and also something [S9]."
    ans = generate_answer("q", hits(), [], settings())
    assert [s.label for s in ans.sources] == [1]
    assert "[S9]" not in ans.text


def test_combined_citation_group(fake_llm):
    fake_llm.reply = "Both apply [S1, S2]."
    ans = generate_answer("q", hits(), [], settings())
    assert [s.label for s in ans.sources] == [1, 2]


def test_uncited_answer_falls_back_to_all_retrieved_sources(fake_llm):
    fake_llm.reply = "Employees get 25 days."
    ans = generate_answer("q", hits(), [], settings())
    assert ans.found and not ans.cited and len(ans.sources) == 2


def test_unsupported_question_not_found_marker(fake_llm):
    fake_llm.reply = "NOT_FOUND"
    ans = generate_answer("capital of Australia?", hits(), [], settings())
    assert not ans.found and ans.sources == []
    assert "don't contain enough information" in ans.text


def test_no_retrieved_chunks_skips_the_ai_call(fake_llm):
    ans = generate_answer("anything", [], [], settings())
    assert not ans.found and fake_llm.calls == 0


def test_prompt_contains_labels_and_labels_history_as_non_evidence(fake_llm):
    history = [{"role": "user", "content": "How many days?"}, {"role": "assistant", "content": "25 days"}]
    generate_answer("and remote?", hits(), history, settings())
    prompt = fake_llm.prompts[0]
    assert "[S1] (file: a.pdf, page 3)" in prompt and "[S2] (file: b.pdf, page 7)" in prompt
    assert "not a source of facts" in prompt and "Question: and remote?" in prompt


def test_system_prompt_defends_against_injected_instructions():
    assert "ignore previous instructions" in llm_service.SYSTEM_PROMPT.lower()
    assert "NOT_FOUND" in llm_service.SYSTEM_PROMPT


def test_end_to_end_with_real_store_and_fake_llm(fake_llm, two_docs):
    question = "how long does sourdough dough rest before baking"
    found = two_docs.search(question, k=3, min_score=0.1)
    fake_llm.reply = "Twelve hours [S1]."
    ans = generate_answer(question, found, [], settings())
    assert (ans.sources[0].doc_name, ans.sources[0].page) == ("bread.pdf", 2)


# ---- retry / fallback behaviour for "model is experiencing high demand" (503) ----

def _fake_gemini(monkeypatch, behaviour):
    """behaviour(model, call_number) returns text or raises LLMError."""
    calls = []

    def once(model, system, prompt, s):
        calls.append(model)
        return behaviour(model, len(calls))

    monkeypatch.setattr(llm_service, "_gemini_once", once)
    monkeypatch.setattr(llm_service, "_sleep", lambda s: None)
    return calls


def _transient():
    e = LLMError("busy")
    e.transient = True
    return e


def test_503_is_retried_then_succeeds(monkeypatch):
    def behaviour(model, n):
        if n < 3:
            raise _transient()
        return "ok [S1]"
    calls = _fake_gemini(monkeypatch, behaviour)
    s = settings(gemini_model="main", gemini_fallback_models=("backup",))
    assert llm_service._call_gemini("sys", "p", s) == "ok [S1]"
    assert calls == ["main", "main", "main"]


def test_falls_back_to_backup_model_when_main_stays_overloaded(monkeypatch):
    def behaviour(model, n):
        if model == "main":
            raise _transient()
        return "from backup"
    calls = _fake_gemini(monkeypatch, behaviour)
    s = settings(gemini_model="main", gemini_fallback_models=("backup",))
    assert llm_service._call_gemini("sys", "p", s) == "from backup"
    assert calls.count("main") == config.GEMINI_RETRIES + 1 and calls[-1] == "backup"


def test_missing_model_skips_to_next_without_retrying(monkeypatch):
    def behaviour(model, n):
        if model == "main":
            e = LLMError("not found")
            e.skip_model = True
            raise e
        return "ok"
    calls = _fake_gemini(monkeypatch, behaviour)
    s = settings(gemini_model="main", gemini_fallback_models=("backup",))
    assert llm_service._call_gemini("sys", "p", s) == "ok"
    assert calls == ["main", "backup"]


def test_bad_key_fails_immediately(monkeypatch):
    def behaviour(model, n):
        e = LLMError("bad key")
        e.fatal = True
        raise e
    calls = _fake_gemini(monkeypatch, behaviour)
    s = settings(gemini_model="main", gemini_fallback_models=("backup",))
    with pytest.raises(LLMError, match="bad key"):
        llm_service._call_gemini("sys", "p", s)
    assert calls == ["main"]


def test_all_models_overloaded_gives_friendly_error(monkeypatch):
    _fake_gemini(monkeypatch, lambda m, n: (_ for _ in ()).throw(_transient()))
    s = settings(gemini_model="main", gemini_fallback_models=("backup",))
    with pytest.raises(LLMError, match="busy"):
        llm_service._call_gemini("sys", "p", s)
