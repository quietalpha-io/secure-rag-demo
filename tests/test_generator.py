"""What reaches the model, and what comes back."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from app.generator import generate
from app.models import AccessLevel, DocumentChunk
from app.retriever import chunks_to_citations

EMAIL = "sam@example.com"


def _result(content: str, score: float = 0.9):
    chunk = DocumentChunk(
        doc_id="d", doc_title="Doc", content=content, access_level=AccessLevel.PUBLIC, chunk_index=0
    )
    return [(chunk, score)]


@pytest.fixture
def fake_openai(monkeypatch):
    """Stand in for the OpenAI client and record what it is sent."""
    sent = []

    class Client:
        def __init__(self, **kwargs):
            self.responses = self

        def create(self, **kwargs):
            sent.append(kwargs)
            return SimpleNamespace(output_text=f"Write to {EMAIL}")

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=Client))
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    return sent


def test_model_never_sees_personal_data(fake_openai):
    answer, _, _, redacted = generate(f"Who is {EMAIL}?", _result(f"Contact {EMAIL} today"))
    assert fake_openai and EMAIL not in str(fake_openai)
    assert EMAIL not in answer and redacted


def test_model_call_asks_the_provider_not_to_store_it(fake_openai):
    generate("q", _result("text"))
    assert fake_openai[0]["store"] is False


def test_no_model_is_called_unless_one_is_chosen(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "")
    answer, *_ = generate("q", _result("the text"))
    assert fake_openai == [] and "the text" in answer


def test_low_score_abstains_without_calling_a_model(fake_openai):
    _, abstained, _, _ = generate("q", _result("text", score=0.1))
    assert abstained and fake_openai == []


def test_citation_excerpt_is_redacted_before_it_is_cut():
    # The address straddles the 200-character cut.
    excerpt = chunks_to_citations(_result("x" * 192 + " " + EMAIL))[0].excerpt
    assert "sam" not in excerpt
