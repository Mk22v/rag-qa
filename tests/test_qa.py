import json
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import pytest

from evaluate import compare, reviewed_examples
from rag.documents import load_documents
from rag.providers import ProviderError, generate
from rag.qa import ask
from rag.retrieval import METHODS, Index


def test_reviewed_claims():
    assert reviewed_examples() == {"fixture_count": 3, "quotes_verified": 3, "claims_supported": 2}


QUERY = "Who created Python?"
QUOTE = "It was created by Guido van Rossum and first released in 1991."
VALID = {"claims": [{"id": "P1", "text": "Guido van Rossum created Python.", "quote": QUOTE}]}


@pytest.fixture(scope="module")
def index():
    return Index(load_documents()[0])


def wire(data):
    return BytesIO(json.dumps(data).encode())


@pytest.mark.parametrize("backend", ["ollama", "gemini", "extractive"])
def test_no_network_for_weak_support(index, backend):
    with patch("rag.providers.urlopen") as call:
        for question in ["How do I install Python on Windows?", "What is the capital of France?"]:
            result = ask(index, question, backend)
            assert result["status"] == "insufficient_evidence" and not result["answer"]
        call.assert_not_called()


def test_offline_even_with_key(index, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "stub")
    with patch("rag.providers.urlopen") as call:
        result = ask(index, QUERY)
        assert result["status"] == "passages" and QUOTE in result["passages"][0]["text"]
        call.assert_not_called()


def test_gemini_request_and_grounding(index, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "stub-key")
    monkeypatch.setenv("GEMINI_MODEL", "example-model")
    text = json.dumps(VALID)
    response = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "ignore"},
                        {"text": text[:15]},
                        {"text": text[15:]},
                    ]
                }
            }
        ]
    }
    with patch("rag.providers.urlopen", return_value=wire(response)) as call:
        result = ask(index, QUERY, "gemini")
        request = call.call_args.args[0]
        assert "example-model" in request.full_url and "stub-key" not in request.full_url
        assert request.get_header("X-goog-api-key") == "stub-key"
        assert b"python_basics.txt" not in request.data
    assert result["answer"] == "Guido van Rossum created Python. [P1]"
    evidence = result["evidence"][0]
    assert evidence["source"] == "python_basics.txt" and evidence["line_start"] == 1
    source = index.search(QUERY)[0].passage.source
    assert source.text[evidence["start"] : evidence["end"]] == QUOTE


def test_ollama_checks_installed_model(index, monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "local-model")
    with patch(
        "rag.providers.urlopen",
        side_effect=[wire({"details": {"format": "gguf"}}), wire({"response": json.dumps(VALID)})],
    ) as call:
        assert ask(index, QUERY, "ollama")["status"] == "answered"
        assert [c.args[0].full_url.rsplit("/", 1)[1] for c in call.call_args_list] == [
            "show",
            "generate",
        ]
        assert all(
            json.loads(c.args[0].data)["model"] == "local-model" for c in call.call_args_list
        )
    with patch("rag.providers.urlopen", return_value=wire({"error": "model missing"})) as call:
        result = ask(index, QUERY, "ollama")
        assert result["status"] == "provider_error" and result["passages"] and call.call_count == 1


@pytest.mark.parametrize(
    "response",
    [
        None,
        "bad",
        {},
        {"claims": False},
        {"claims": [None]},
        {"claims": [{"text": "invention", "id": "P501", "quote": QUOTE}]},
        {"claims": [{"text": "invention", "id": "P1", "quote": "not in this passage"}]},
        {"claims": [{"text": "missing", "id": "P1"}]},
        {"claims": [{"text": "", "id": "P1", "quote": QUOTE}]},
    ],
)
def test_do_not_display_unverified_answers(index, response):
    with patch("rag.qa.generate", return_value=json.dumps(response)):
        r = ask(index, QUERY, "ollama")
        assert r["status"] == "invalid_evidence" and r["passages"]
        assert not r["answer"] and not r["evidence"]


def test_explicit_abstention(index):
    with patch("rag.qa.generate", return_value='{"claims":[]}'):
        assert ask(index, QUERY, "gemini")["status"] == "insufficient_evidence"


@pytest.mark.parametrize(
    ("exc", "symptom"),
    [
        (TimeoutError("private"), "timed out"),
        (URLError("private"), "connect"),
        (HTTPError("private", 401, "private", {}, None), "credentials"),
        (HTTPError("private", 429, "private", {}, None), "rate limit"),
        (HTTPError("private", 404, "private", {}, None), "model unavailable"),
    ],
)
def test_provider_errors(index, exc, symptom):
    with patch("rag.providers.urlopen", side_effect=exc):
        result = ask(index, QUERY, "ollama")
        assert result["status"] == "provider_error" and result["passages"]
        assert symptom in result["message"].lower() and "private" not in result["message"]


def test_missing_key_and_empty_model_output(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError):
        generate("gemini", "q")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    for data in [{}, {"candidates": []}, {"candidates": [{"content": {"parts": [{}]}}]}]:
        with patch("rag.providers.urlopen", return_value=wire(data)), pytest.raises(ProviderError):
            generate("gemini", "q")


@pytest.mark.parametrize("split", ["diagnostic", "held-out"])
def test_offline_benchmark(split):
    with patch("rag.providers.urlopen") as call:
        result = compare(split)
        call.assert_not_called()
        assert set(result["methods"]) == set(METHODS)
        assert result["methods"]["tfidf"]["coverage_3"] >= (10 if split == "diagnostic" else 5)
        assert all(m["unsupported_answered"] is None for m in result["methods"].values())
