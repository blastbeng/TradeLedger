"""Closed-market cache gate: matrix tests across roles and providers.

The fail-closed market gate must serve responses cached during market hours
for the actually configured (provider, model) key, and raise
MarketClosedError without any provider call when nothing is cached.
"""
import pytest

from src.llm import cache
from src.llm.cache import MarketClosedError, get_cached_llm_response

ROLES = ("mind", "actuator", "weak", "sentiment")
PROVIDERS = ("ollama", "openai", "g4f")

_MODEL_LIST_ATTRS = [
    "OLLAMA_MODEL", "OPENAI_MODEL",
    "OLLAMA_MIND_MODEL", "OLLAMA_ACTUATOR_MODEL", "OLLAMA_WEAK_MODEL", "OLLAMA_SENTIMENT_MODEL",
    "OPENAI_MIND_MODEL", "OPENAI_ACTUATOR_MODEL", "OPENAI_WEAK_MODEL", "OPENAI_SENTIMENT_MODEL",
    "OLLAMA_FALLBACK_MODEL", "OLLAMA_MIND_FALLBACK_MODEL", "OLLAMA_ACTUATOR_FALLBACK_MODEL",
    "OLLAMA_WEAK_FALLBACK_MODEL", "OLLAMA_SENTIMENT_FALLBACK_MODEL",
    "OPENAI_FALLBACK_MODEL", "OPENAI_MIND_FALLBACK_MODEL", "OPENAI_ACTUATOR_FALLBACK_MODEL",
    "OPENAI_WEAK_FALLBACK_MODEL", "OPENAI_SENTIMENT_FALLBACK_MODEL",
]
_STR_ATTRS = [
    "LLM_MIND_PROVIDER", "LLM_ACTUATOR_PROVIDER", "LLM_WEAK_PROVIDER", "LLM_SENTIMENT_PROVIDER",
    "LLM_FALLBACK_PROVIDER", "LLM_MIND_FALLBACK_PROVIDER", "LLM_ACTUATOR_FALLBACK_PROVIDER",
    "LLM_WEAK_FALLBACK_PROVIDER", "LLM_SENTIMENT_FALLBACK_PROVIDER",
    "LLM_MIND_TEMPERATURE", "LLM_ACTUATOR_TEMPERATURE", "LLM_WEAK_TEMPERATURE",
    "LLM_SENTIMENT_TEMPERATURE",
]


class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value

    def setex(self, key, ttl, value):
        self.store[key] = value

    def delete(self, *keys):
        for key in keys:
            self.store.pop(key, None)

    def exists(self, key):
        return key in self.store


@pytest.fixture
def fake_redis(monkeypatch):
    redis_client = FakeRedis()
    monkeypatch.setattr(cache, "get_redis_client", lambda: redis_client)
    monkeypatch.setattr(cache, "save_llm_metrics", lambda metric: None)
    return redis_client


@pytest.fixture(autouse=True)
def isolated_llm_settings(monkeypatch):
    s = cache.settings
    for attr in _MODEL_LIST_ATTRS:
        monkeypatch.setattr(s, attr, [], raising=False)
    for attr in _STR_ATTRS:
        monkeypatch.setattr(s, attr, "", raising=False)
    monkeypatch.setattr(s, "LLM_FALLBACK_ENABLED", False)
    monkeypatch.setattr(s, "LLM_TEMPERATURE", 0.1)
    yield


def _configure_primary(monkeypatch, provider, role, model):
    monkeypatch.setattr(cache.settings, "LLM_PROVIDER", provider)
    if provider == "g4f":
        monkeypatch.setattr("src.llm.g4f_client._get_g4f_models", lambda model_type: [model])
    else:
        monkeypatch.setattr(cache.settings, f"{provider.upper()}_{role.upper()}_MODEL", [model])


def _forbid_provider_calls(monkeypatch):
    calls = []

    def _fail(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("LLM provider call attempted while market is closed")

    monkeypatch.setattr(cache, "_execute_primary_call", _fail)
    monkeypatch.setattr(cache, "_execute_fallback_call", _fail)
    monkeypatch.setattr(cache, "_try_aol_model", _fail)
    return calls


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_closed_market_serves_cached_entry_from_real_configured_key(monkeypatch, fake_redis, role, provider):
    model = f"{provider}-{role}-model"
    _configure_primary(monkeypatch, provider, role, model)

    # Market open: populate the cache through the real store path.
    monkeypatch.setattr(cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(cache, "_should_use_primary_model", lambda *a, **k: True)
    called = []
    monkeypatch.setattr(
        cache,
        "_execute_primary_call",
        lambda *args, **kwargs: (called.append(1) or ("cached response", {"total_tokens": 5}, provider, model, False)),
    )
    open_result = get_cached_llm_response(
        prompt="test prompt", system_prompt="test system", model_type=role, request_type="test"
    )
    assert open_result["response"] == "cached response"
    assert called, "open-market path should have called the primary provider"
    assert len(fake_redis.store) == 1

    # Market closed: same call must be served from cache without any provider call.
    monkeypatch.setattr(cache, "is_market_session_active", lambda: False)
    _forbid_provider_calls(monkeypatch)
    closed_result = get_cached_llm_response(
        prompt="test prompt", system_prompt="test system", model_type=role, request_type="test"
    )
    assert closed_result["response"] == "cached response"
    assert closed_result["provider"] == provider
    assert closed_result["model"] == model


@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_closed_market_raises_when_nothing_cached(monkeypatch, fake_redis, role, provider):
    model = f"{provider}-{role}-model"
    _configure_primary(monkeypatch, provider, role, model)
    monkeypatch.setattr(cache, "is_market_session_active", lambda: False)
    calls = _forbid_provider_calls(monkeypatch)

    with pytest.raises(MarketClosedError):
        get_cached_llm_response(
            prompt="test prompt", system_prompt="test system", model_type=role, request_type="test"
        )
    assert not calls


@pytest.mark.parametrize("provider", ("ollama", "openai"))
def test_closed_market_sentiment_without_models_uses_weak_store_key(monkeypatch, fake_redis, provider):
    model = f"{provider}-weak-model"
    _configure_primary(monkeypatch, provider, "weak", model)

    # Market open: sentiment has no dedicated model, so the store path falls back to weak.
    monkeypatch.setattr(cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(cache, "_should_use_primary_model", lambda *a, **k: True)
    monkeypatch.setattr(cache, "_execute_primary_call", lambda *a, **k: ("weak response", {}, provider, model, False))
    open_result = get_cached_llm_response(
        prompt="test prompt", system_prompt="test system", model_type="sentiment", request_type="test"
    )
    assert open_result["response"] == "weak response"
    assert len(fake_redis.store) == 1

    monkeypatch.setattr(cache, "is_market_session_active", lambda: False)
    _forbid_provider_calls(monkeypatch)
    closed_result = get_cached_llm_response(
        prompt="test prompt", system_prompt="test system", model_type="sentiment", request_type="test"
    )
    assert closed_result["response"] == "weak response"


def test_closed_market_serves_entry_stored_under_fallback_model(monkeypatch, fake_redis):
    _configure_primary(monkeypatch, "ollama", "actuator", "ollama-actuator-model")
    monkeypatch.setattr(cache.settings, "LLM_FALLBACK_ENABLED", True)
    monkeypatch.setattr(cache.settings, "LLM_ACTUATOR_FALLBACK_PROVIDER", "openai")
    monkeypatch.setattr(cache.settings, "OPENAI_ACTUATOR_FALLBACK_MODEL", ["openai-fallback-model"])

    # Simulate the store path taking the fallback-only branch.
    monkeypatch.setattr(cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(cache, "_should_use_primary_model", lambda *a, **k: False)
    monkeypatch.setattr(
        cache, "_execute_primary_call",
        lambda provider, models, *a, **k: ("fallback response", {}, provider, models[0], False),
    )
    open_result = get_cached_llm_response(
        prompt="fallback prompt", system_prompt="sys", model_type="actuator", request_type="test"
    )
    assert open_result["provider"] == "openai"
    assert open_result["model"] == "openai-fallback-model"
    assert len(fake_redis.store) == 1

    monkeypatch.setattr(cache, "is_market_session_active", lambda: False)
    _forbid_provider_calls(monkeypatch)
    closed_result = get_cached_llm_response(
        prompt="fallback prompt", system_prompt="sys", model_type="actuator", request_type="test"
    )
    assert closed_result["response"] == "fallback response"
    assert closed_result["model"] == "openai-fallback-model"


def test_get_fallback_provider_config_picks_single_model(monkeypatch):
    monkeypatch.setattr(cache.settings, "LLM_ACTUATOR_FALLBACK_PROVIDER", "ollama")
    monkeypatch.setattr(cache.settings, "OLLAMA_ACTUATOR_FALLBACK_MODEL", ["m1", "m2"])
    provider, model, base_url, api_key = cache._get_fallback_provider_config("actuator", "openai")
    assert provider == "ollama"
    assert model in ("m1", "m2")


def test_get_fallback_provider_config_none_when_unconfigured():
    assert cache._get_fallback_provider_config("actuator") == (None, None, None, None)
