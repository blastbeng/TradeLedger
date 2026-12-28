"""Health-check role coverage tests (issue #33).

``check_llm_health`` must probe every first-class role, including ``sentiment``.
All HTTP is routed through ``httpx.MockTransport`` and sockets are blocked.
"""
import socket

import httpx
import pytest

import src.llm.llm_client as llm_client
from src.config.settings import settings

_ROLES = ("mind", "actuator", "weak", "sentiment", "aol")

_DEFAULTS = {
    "LLM_PROVIDER": "openai",
    "LLM_MIND_PROVIDER": "",
    "LLM_ACTUATOR_PROVIDER": "",
    "LLM_WEAK_PROVIDER": "",
    "LLM_SENTIMENT_PROVIDER": "",
    "AOL_LLM_PROVIDER": "",
    "AOL_LLM_MODEL": [],
    "AOL_BASE_URL": None,
    "AOL_LLM_API_KEY": None,
    "LLM_PROXY_URL": None,
    "LLM_PROXY_CA_BUNDLE": None,
}
for _family in ("OPENAI", "OLLAMA"):
    for _role in ("", "_MIND", "_ACTUATOR", "_WEAK", "_SENTIMENT"):
        _DEFAULTS[f"{_family}{_role}_MODEL"] = []
        _DEFAULTS[f"{_family}{_role}_BASE_URL"] = None
        _DEFAULTS[f"{_family}{_role}_API_KEY"] = None


@pytest.fixture(autouse=True)
def _isolate_health(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("real network connection attempted during unit test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)


def _apply(monkeypatch, **overrides):
    values = dict(_DEFAULTS)
    values.update(overrides)
    for field, value in values.items():
        assert field in type(settings).model_fields, f"unknown settings field: {field}"
        monkeypatch.setattr(settings, field, value)


def _mock_http(monkeypatch, status=200):
    requests = []

    def handler(request):
        requests.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(status, json={"data": [], "models": []})

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _factory(*args, **kwargs):
        return real_client(transport=transport, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(llm_client.httpx, "Client", _factory)
    return requests


def test_all_five_roles_present(monkeypatch):
    _apply(
        monkeypatch,
        OPENAI_BASE_URL="http://openai.test",
        OPENAI_MODEL=["global-model"],
        AOL_LLM_PROVIDER="openai",
        AOL_LLM_MODEL=["aol-model"],
        AOL_BASE_URL="http://aol.test",
    )
    _mock_http(monkeypatch)

    results = llm_client.check_llm_health()

    assert set(_ROLES) <= set(results)
    for role in _ROLES:
        assert set(results[role]) == {"status", "provider", "model", "error"}
        assert results[role]["status"] == "connected"


def test_sentiment_role_uses_its_own_provider_model_and_base_url(monkeypatch):
    _apply(
        monkeypatch,
        LLM_PROVIDER="openai",
        OPENAI_BASE_URL="http://openai.test",
        OPENAI_MODEL=["global-model"],
        LLM_SENTIMENT_PROVIDER="ollama",
        OLLAMA_SENTIMENT_BASE_URL="http://sentiment.test/",
        OLLAMA_SENTIMENT_MODEL=["bge-m3"],
        OLLAMA_SENTIMENT_API_KEY="sentiment-key",
    )
    requests = _mock_http(monkeypatch)

    results = llm_client.check_llm_health()

    assert results["sentiment"] == {
        "status": "connected",
        "provider": "ollama",
        "model": "bge-m3",
        "error": None,
    }
    # mind/actuator/weak use the global OpenAI provider; sentiment probes its own Ollama URL.
    assert requests == [
        ("http://openai.test/models", None),
        ("http://openai.test/models", None),
        ("http://openai.test/models", None),
        ("http://sentiment.test/api/tags", "Bearer sentiment-key"),
    ]


def test_sentiment_role_falls_back_to_global_provider_when_unset(monkeypatch):
    _apply(
        monkeypatch,
        LLM_PROVIDER="openai",
        OPENAI_BASE_URL="http://openai.test",
        OPENAI_MODEL=["global-model"],
        OPENAI_API_KEY="test-openai-key",
    )
    requests = _mock_http(monkeypatch)

    results = llm_client.check_llm_health()

    assert results["sentiment"] == {
        "status": "connected",
        "provider": "openai",
        "model": "global-model",
        "error": None,
    }
    assert all(url == "http://openai.test/models" for url, _ in requests)
    assert all(auth == "Bearer test-openai-key" for _, auth in requests)
    assert len(requests) == 4  # mind, actuator, weak, sentiment (aol unconfigured -> no HTTP)


def test_sentiment_unknown_provider_fails_closed_without_http(monkeypatch):
    _apply(
        monkeypatch,
        LLM_PROVIDER="openai",
        OPENAI_BASE_URL="http://openai.test",
        OPENAI_MODEL=["global-model"],
        LLM_SENTIMENT_PROVIDER="bogus-provider",
    )
    requests = _mock_http(monkeypatch)

    results = llm_client.check_llm_health()

    assert results["sentiment"] == {
        "status": "disconnected",
        "provider": "bogus-provider",
        "model": "unknown",
        "error": "Unsupported LLM provider: bogus-provider",
    }
    assert results["mind"]["status"] == "connected"
    assert results["actuator"]["status"] == "connected"
    assert results["weak"]["status"] == "connected"
    # The unsupported sentiment role must never hit HTTP.
    assert len(requests) == 3
