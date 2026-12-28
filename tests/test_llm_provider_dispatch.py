"""Provider dispatch tests for the LLM gateway (issue #32).

Drives the real gateway path (cache -> ``_get_*_response`` ->
``_execute_llm_request``) with an ``httpx.MockTransport``: provider endpoint
and payload selection plus fail-closed unknown-provider behaviour, sync and
async. Redis/DB are mocked by the autouse fixture in ``conftest.py``.
"""
import json

import httpx
import pytest

import src.llm.cache as llm_cache
import src.llm.llm_client as llm_client
from tests.test_llm_client_http import (
    _install_transport,
    _no_real_network,
    _reset_llm_settings,
)


@pytest.fixture(autouse=True)
def _network_guard(_no_real_network):
    """Apply the socket-blocking guard from ``test_llm_client_http``."""
    yield


def _prepare_gateway(monkeypatch, provider, models=None, base_url=None):
    _reset_llm_settings(monkeypatch, provider, models=models, base_url=base_url)
    monkeypatch.setattr(llm_cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(llm_cache, "_save_metric", lambda *a, **k: None)
    monkeypatch.setattr(llm_cache, "remove_model_from_blacklist", lambda *a, **k: None)
    monkeypatch.setattr(llm_cache, "_should_use_primary_model", lambda *a, **k: True)


@pytest.mark.parametrize(
    "provider,model,base_url,response,expected_url,expected_answer",
    [
        (
            "ollama",
            "llama-test",
            "http://ollama.test/",
            {"message": {"content": "ollama-answer"}, "prompt_eval_count": 11, "eval_count": 7},
            "http://ollama.test/api/chat",
            "ollama-answer",
        ),
        (
            "openai",
            "gpt-test",
            "http://openai.test/",
            {
                "choices": [{"message": {"content": "openai-answer"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11},
            },
            "http://openai.test/chat/completions",
            "openai-answer",
        ),
    ],
    ids=["ollama", "openai"],
)
def test_gateway_dispatch_uses_provider_endpoint(
    monkeypatch, provider, model, base_url, response, expected_url, expected_answer
):
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.read())
        return httpx.Response(200, json=response)

    _install_transport(monkeypatch, handler)
    _prepare_gateway(monkeypatch, provider, models=[model], base_url=base_url)

    result = llm_cache.get_cached_llm_response(
        prompt="hello", system_prompt="sys", model_type="actuator"
    )

    assert result == {
        "response": expected_answer,
        "provider": provider,
        "model": model,
        "is_fallback": False,
    }
    assert captured["url"] == expected_url
    payload = captured["payload"]
    assert payload["model"] == model
    assert payload["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    if provider == "ollama":
        assert payload["stream"] is False


def test_unknown_provider_fails_closed_in_config_helpers(monkeypatch):
    _reset_llm_settings(monkeypatch, "bogus", models=["model-x"], base_url="http://bogus.test")

    with pytest.raises(ValueError, match="Unsupported LLM provider: bogus"):
        llm_cache._get_primary_provider_config("actuator")
    with pytest.raises(ValueError, match="Unsupported LLM provider: bogus"):
        llm_cache._get_weak_model_config()
    with pytest.raises(ValueError, match="Unsupported LLM provider: bogus"):
        llm_cache._get_max_input_tokens("bogus", "actuator", False)


async def test_unknown_provider_fails_closed_through_sync_and_async_entry_points(monkeypatch):
    def handler(request):
        raise AssertionError(f"unexpected HTTP call to {request.url}")

    _install_transport(monkeypatch, handler)
    _prepare_gateway(monkeypatch, "bogus", models=["model-x"], base_url="http://bogus.test")

    with pytest.raises(ValueError, match="Unsupported LLM provider: bogus"):
        llm_client.get_llm_response("hello", system_prompt="sys", model_type="actuator")
    with pytest.raises(ValueError, match="Unsupported LLM provider: bogus"):
        await llm_client.get_llm_response_async("hello", system_prompt="sys", model_type="actuator")
