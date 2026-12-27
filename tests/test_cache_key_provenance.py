"""Cache key/provenance tests for the LLM gateway (issue #3).

A cached response must be stored and looked up under the (provider, model)
that actually produced it, never under ``models[0]``; fallback and AOL results
use their own namespace, and mismatched entries are never served.
"""
import json

import pytest

import src.llm.llm_client as llm_client
from src.config.settings import settings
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


@pytest.fixture
def env(monkeypatch):
    redis, metrics = FakeRedis(), []
    monkeypatch.setattr(llm_cache, "get_redis_client", lambda: redis)
    monkeypatch.setattr(llm_cache, "_save_metric", metrics.append)
    monkeypatch.setattr(llm_cache, "remove_model_from_blacklist", lambda *a, **k: None)
    monkeypatch.setattr(llm_cache, "is_market_session_active", lambda: True)
    monkeypatch.setattr(llm_cache, "_should_use_primary_model", lambda *a, **k: True)
    for attr, value in (("LLM_FALLBACK_ENABLED", False), ("AOL_LLM_PROVIDER", ""), ("AOL_LLM_MODEL", [])):
        monkeypatch.setattr(settings, attr, value)
    return redis, metrics


def _key(provider, model):
    return llm_cache._build_cache_key(
        None, "System", "actuator", provider, model, 0.1, None, "Test prompt"
    )


def _cached(provider, model, response):
    return json.dumps({"response": response, "provider": provider, "model": model, "is_fallback": False})


def _primary(monkeypatch, models, provider="openai"):
    monkeypatch.setattr(
        llm_cache, "_get_primary_provider_config",
        lambda model_type: (provider, list(models), "http://llm", "key"),
    )


def _call():
    return llm_cache.get_cached_llm_response(
        prompt="Test prompt", system_prompt="System", model_type="actuator", temperature=0.1
    )


def _answer(text):
    return lambda **kwargs: {"content": text, "usage": {}}


def _forbidden(**kwargs):
    raise AssertionError("provider must not be called")


def test_store_key_derives_from_executed_model_not_models_zero(env, monkeypatch):
    redis, _ = env
    _primary(monkeypatch, ["m1", "m2"])
    monkeypatch.setattr(llm_cache.random, "sample", lambda seq, k: ["m2", "m1"])
    monkeypatch.setattr(llm_client, "_get_openai_response", _answer("answer from m2"))

    result = _call()

    assert result["response"] == "answer from m2"
    assert result["provider"] == "openai" and result["model"] == "m2"
    assert _key("openai", "m2") in redis.store
    assert _key("openai", "m1") not in redis.store
    assert json.loads(redis.store[_key("openai", "m2")])["model"] == "m2"


def test_subsequent_call_for_m1_does_not_get_m2_response(env, monkeypatch):
    redis, _ = env
    redis.store[_key("openai", "m2")] = _cached("openai", "m2", "stale m2 answer")
    _primary(monkeypatch, ["m1"])
    monkeypatch.setattr(llm_client, "_get_openai_response", _answer("fresh m1 answer"))

    result = _call()

    assert result["response"] == "fresh m1 answer"
    assert result["model"] == "m1"
    assert json.loads(redis.store[_key("openai", "m1")])["model"] == "m1"


def test_blacklisted_and_mismatched_entries_are_not_served(env, monkeypatch):
    redis, _ = env
    redis.store[_key("openai", "m2")] = _cached("openai", "m2", "cached m2 answer")
    redis.store["llm:blacklist:m2"] = "1"
    _primary(monkeypatch, ["m1", "m2"])
    monkeypatch.setattr(llm_client, "_get_openai_response", _answer("executed m1"))
    assert _call()["response"] == "executed m1"

    # Legacy poisoned entry: m2's answer stored under m1's key.
    redis.store.clear()
    _primary(monkeypatch, ["m1"])
    redis.store[_key("openai", "m1")] = _cached("openai", "m2", "poisoned m2 answer")
    monkeypatch.setattr(llm_client, "_get_openai_response", _answer("fresh m1 answer"))
    result = _call()
    assert result["response"] == "fresh m1 answer"
    assert json.loads(redis.store[_key("openai", "m1")])["response"] == "fresh m1 answer"


def test_cache_hit_returns_stored_provider_and_model(env, monkeypatch):
    redis, metrics = env
    redis.store[_key("openai", "m2")] = _cached("openai", "m2", "cached m2 answer")
    _primary(monkeypatch, ["m1", "m2"])
    monkeypatch.setattr(llm_client, "_get_openai_response", _forbidden)

    result = _call()

    assert result["response"] == "cached m2 answer"
    assert result["provider"] == "openai" and result["model"] == "m2"
    assert metrics[-1]["cache_hit"] == 1 and metrics[-1]["model"] == "m2"


def test_fallback_result_stored_under_used_provider_model(env, monkeypatch):
    redis, _ = env
    _primary(monkeypatch, ["m1"])
    monkeypatch.setattr(llm_client, "_get_openai_response",
                        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("primary failed")))
    monkeypatch.setattr(
        llm_cache, "_execute_fallback_call",
        lambda *args, **kwargs: ("fallback answer", {}, "ollama", "fb-model", True),
    )

    result = _call()

    assert result["response"] == "fallback answer"
    assert result["provider"] == "ollama" and result["model"] == "fb-model"
    assert result["is_fallback"] is True
    assert _key("ollama", "fb-model") in redis.store
    assert _key("openai", "m1") not in redis.store


def test_aol_result_stored_under_used_provider_model(env, monkeypatch):
    redis, _ = env
    _primary(monkeypatch, ["m1"])
    monkeypatch.setattr(llm_cache, "_execute_primary_call",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("primary failed")))
    monkeypatch.setattr(llm_cache, "_execute_fallback_call",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("fallback failed")))
    monkeypatch.setattr(llm_cache, "_try_aol_model",
                        lambda *a, **k: ("aol answer", {}, "openai", "aol-model"))

    result = _call()

    assert result["response"] == "aol answer"
    assert result["provider"] == "openai" and result["model"] == "aol-model"
    assert result["is_fallback"] is True
    assert _key("openai", "aol-model") in redis.store
    assert _key("openai", "m1") not in redis.store


def test_market_closed_gate_serves_used_model_and_fails_closed(env, monkeypatch):
    redis, _ = env
    monkeypatch.setattr(llm_cache, "is_market_session_active", lambda: False)
    _primary(monkeypatch, ["m1", "m2"])
    monkeypatch.setattr(llm_client, "_get_openai_response", _forbidden)

    # Empty cache: fail closed (no provider call).
    with pytest.raises(llm_cache.MarketClosedError):
        _call()

    # Entry cached during market hours under the executed model is served.
    redis.store[_key("openai", "m2")] = _cached("openai", "m2", "cached during market hours")
    result = _call()
    assert result["response"] == "cached during market hours"
    assert result["provider"] == "openai" and result["model"] == "m2"
