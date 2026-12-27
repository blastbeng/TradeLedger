"""Prompt caching provider selection tests.

Free-tier model families routed through the OpenAI-compatible LiteLLM router
(e.g. ``openrouter/free``) must match caching-provider entries by model prefix,
while Synthetic models stay untouched.
"""
import pytest

import src.llm.llm_client as llm_client
from src.config.settings import Settings, settings
from src.llm import cache as llm_cache


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None, **kwargs):
        self.store[key] = value
        return True

    def setex(self, key, ttl, value):
        return self.set(key, value)

    def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += key in self.store
            self.store.pop(key, None)
        return removed

    def exists(self, key):
        return 1 if key in self.store else 0

    def ttl(self, key):
        return 1800 if key in self.store else -2

    def incr(self, key):
        self.store[key] = str(int(self.store.get(key, 0)) + 1)
        return int(self.store[key])

    def expire(self, key, ttl):
        return True


def test_default_caching_providers_are_free_families_without_deepseek():
    fields = Settings.model_fields
    providers = fields["LLM_PROMPT_CACHING_PROVIDERS"].default
    control = fields["LLM_PROMPT_CACHING_CONTROL_PROVIDERS"].default

    assert "deepseek" not in providers
    assert providers == ["openrouter", "cloudflare", "gemini", "groq"]
    assert control == ["openrouter", "cloudflare", "gemini", "groq"]


@pytest.mark.parametrize(
    "provider,model,configured,expected",
    [
        ("openai", "openrouter/free", ["openrouter", "cloudflare", "gemini", "groq"], True),
        ("openai", "openrouter/free", ["openrouter/*"], True),
        ("openai", "cloudflare/@cf/meta/llama", ["cloudflare"], True),
        ("openai", "gemini/gemini-2.0-flash", ["gemini"], True),
        ("openai", "groq/llama-3.1-8b", ["groq"], True),
        ("openrouter", None, ["openrouter"], True),
        ("openai", "synthetic/syn:large:text", ["openrouter", "cloudflare", "gemini", "groq"], False),
        ("openai", "openrouter/free", [], False),
        ("openai", "openrouter/free", ["deepseek"], False),
    ],
)
def test_provider_matches_prompt_caching(provider, model, configured, expected):
    assert llm_cache._provider_matches_prompt_caching(provider, model, configured) is expected


def _captured_add_cache_control(monkeypatch, model):
    redis = FakeRedis()
    monkeypatch.setattr(llm_cache, "get_redis_client", lambda: redis)
    monkeypatch.setattr(llm_cache, "_save_metric", lambda *a, **k: None)
    monkeypatch.setattr(llm_cache, "remove_model_from_blacklist", lambda *a, **k: None)
    monkeypatch.setattr(llm_cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(llm_cache, "_should_use_primary_model", lambda *a, **k: True)
    monkeypatch.setattr(settings, "LLM_FALLBACK_ENABLED", False)
    monkeypatch.setattr(settings, "AOL_LLM_PROVIDER", "")
    monkeypatch.setattr(settings, "AOL_LLM_MODEL", [])
    monkeypatch.setattr(settings, "LLM_PROMPT_CACHING_ENABLED", True)
    monkeypatch.setattr(
        settings,
        "LLM_PROMPT_CACHING_CONTROL_PROVIDERS",
        ["openrouter", "cloudflare", "gemini", "groq"],
    )
    monkeypatch.setattr(
        llm_cache,
        "_get_primary_provider_config",
        lambda model_type: ("openai", [model], "http://llm", "key"),
    )
    captured = {}

    def _answer(**kwargs):
        captured.update(kwargs)
        return {"content": "ok", "usage": {}}

    monkeypatch.setattr(llm_client, "_get_openai_response", _answer)
    result = llm_cache.get_cached_llm_response(
        prompt="",
        system_prompt="System",
        ttl=300,
        model_type="actuator",
        temperature=0.1,
        messages=[{"role": "user", "content": "hello"}],
    )
    assert result["response"] == "ok"
    return captured["add_cache_control"]


def test_primary_call_sets_cache_control_for_free_model_prefix(monkeypatch):
    assert _captured_add_cache_control(monkeypatch, "openrouter/free") is True


def test_primary_call_does_not_set_cache_control_for_synthetic_model(monkeypatch):
    assert _captured_add_cache_control(monkeypatch, "synthetic/syn:small:text") is False
