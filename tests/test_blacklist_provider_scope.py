"""Provider-scoped failure counters and blacklist keys (issue #14).

A failure on one provider must never blacklist a same-named model on another
provider, and a success on provider A must not reset provider B counters.
Legacy model-only keys are still honoured on read for back-compat.
"""
import fnmatch
from datetime import datetime, timedelta, timezone

import pytest

from src.llm import cache as llm_cache


class FakeRedis:
    def __init__(self):
        self.store = {}
        self.ttls = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None, **kwargs):
        self.store[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def setex(self, key, ttl, value):
        self.store[key] = value
        self.ttls[key] = ttl
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += key in self.store
            self.store.pop(key, None)
            self.ttls.pop(key, None)
        return removed

    def exists(self, key):
        return 1 if key in self.store else 0

    def ttl(self, key):
        if key not in self.store:
            return -2
        return self.ttls.get(key, 1800)

    def incr(self, key):
        self.store[key] = str(int(self.store.get(key, 0)) + 1)
        return int(self.store[key])

    def expire(self, key, ttl):
        self.ttls[key] = ttl
        return True

    def scan(self, cursor=0, match=None, count=100):
        keys = [k for k in self.store if match is None or fnmatch.fnmatch(k, match)]
        return 0, keys


@pytest.fixture
def env(monkeypatch):
    redis = FakeRedis()
    db_adds, db_removals = [], []
    monkeypatch.setattr(llm_cache, "get_redis_client", lambda: redis)
    monkeypatch.setattr(
        llm_cache, "add_model_to_blacklist",
        lambda model, provider, reason, expires_at: db_adds.append((model, provider)),
    )
    monkeypatch.setattr(
        llm_cache, "remove_model_from_blacklist",
        lambda model, provider=None: db_removals.append((model, provider)),
    )
    return redis, db_adds, db_removals


def _fail_n(redis, model, provider, n=5):
    for i in range(n):
        llm_cache._record_model_failure(redis, model, provider, f"boom {i}")


def test_fallback_failure_does_not_blacklist_primary_same_model_name(env):
    redis, db_adds, _ = env
    _fail_n(redis, "shared-model", "ollama")

    assert llm_cache._is_model_blacklisted(redis, "shared-model", "ollama") is True
    assert llm_cache._is_model_blacklisted(redis, "shared-model", "openai") is False
    # No legacy model-only blacklist key was written.
    assert "llm:blacklist:shared-model" not in redis.store
    assert "llm:blacklist:ollama:shared-model" in redis.store
    assert db_adds == [("shared-model", "ollama")]


def test_scoped_blacklist_does_not_leak_to_other_provider(env):
    redis, _, _ = env
    redis.store["llm:blacklist:openai:m1"] = "1"

    assert llm_cache._is_model_blacklisted(redis, "m1", "openai") is True
    assert llm_cache._is_model_blacklisted(redis, "m1", "ollama") is False
    assert llm_cache._is_model_blacklisted(redis, "m1") is False


def test_success_on_other_provider_does_not_reset_counters(env):
    redis, _, db_removals = env
    _fail_n(redis, "shared-model", "ollama", n=3)
    assert int(redis.store["llm:fail_count:ollama:shared-model"]) == 3

    llm_cache._record_model_success(redis, "shared-model", "openai")
    assert redis.store["llm:fail_count:ollama:shared-model"] == "3"
    assert ("shared-model", "openai") in db_removals

    llm_cache._record_model_success(redis, "shared-model", "ollama")
    assert "llm:fail_count:ollama:shared-model" not in redis.store
    assert ("shared-model", "ollama") in db_removals


def test_legacy_blacklist_key_honoured_on_read(env):
    redis, _, _ = env
    redis.store["llm:blacklist:legacy-model"] = "1"

    assert llm_cache._is_model_blacklisted(redis, "legacy-model") is True
    assert llm_cache._is_model_blacklisted(redis, "legacy-model", "openai") is True
    assert llm_cache._is_model_blacklisted(redis, "legacy-model", "ollama") is True
    assert llm_cache._is_model_blacklisted(redis, "other-model", "openai") is False


def test_recovery_probe_clears_scoped_keys(env):
    redis, _, db_removals = env
    redis.store["llm:blacklist:openai:m1"] = "1"
    redis.ttls["llm:blacklist:openai:m1"] = 30
    redis.store["llm:fail_count:openai:m1"] = "1"
    redis.store["llm:blacklist_level:openai:m1"] = "1"

    assert llm_cache._is_model_blacklisted(redis, "m1", "openai") is False
    assert "llm:blacklist:openai:m1" not in redis.store
    assert "llm:fail_count:openai:m1" not in redis.store
    assert "llm:blacklist_level:openai:m1" not in redis.store
    assert db_removals == [("m1", "openai")]


def test_sync_blacklist_from_db_writes_provider_scoped_keys(env, monkeypatch):
    redis, _, db_removals = env
    future = datetime.now(timezone.utc) + timedelta(minutes=30)
    past = datetime.now(timezone.utc) - timedelta(minutes=5)
    monkeypatch.setattr(
        llm_cache, "get_active_blacklisted_models",
        lambda: [
            {"model": "m1", "provider": "openai", "expires_at": future},
            {"model": "m2", "provider": "ollama", "expires_at": past},
        ],
    )

    llm_cache._sync_blacklist_from_db()

    assert "llm:blacklist:openai:m1" in redis.store
    assert "llm:blacklist:m1" not in redis.store
    assert ("m2", "ollama") in db_removals


def test_stats_parse_scoped_and_legacy_keys(env):
    redis, _, _ = env
    redis.store["llm:fail_count:openai:gpt-4"] = "2"
    redis.store["llm:blacklist_level:openai:gpt-4"] = "2"
    redis.store["llm:blacklist:openai:gpt-4"] = "1"
    redis.ttls["llm:blacklist:openai:gpt-4"] = 1200
    # Legacy model-only key whose model name itself contains a colon.
    redis.store["llm:fail_count:qwen2.5:7b"] = "3"
    # Scoped key whose model name contains a colon.
    redis.store["llm:blacklist:ollama:qwen2.5:7b"] = "1"

    stats = llm_cache.get_model_failure_stats()
    by_key = {(s["provider"], s["model"]): s for s in stats}

    entry = by_key[("openai", "gpt-4")]
    assert entry["fail_count"] == 2
    assert entry["blacklist_level"] == 2
    assert entry["blacklisted"] is True
    assert entry["ttl_remaining"] == 1200

    legacy = by_key[(None, "qwen2.5:7b")]
    assert legacy["fail_count"] == 3
    assert legacy["blacklisted"] is False

    scoped_ollama = by_key[("ollama", "qwen2.5:7b")]
    assert scoped_ollama["blacklisted"] is True


def test_cache_candidates_skip_provider_scoped_blacklist(env):
    redis, _, _ = env
    redis.store["llm:blacklist:openai:m2"] = "1"

    openai_candidates = llm_cache._resolve_cache_key_candidates(
        None, "sys", "actuator", "openai", ["m1", "m2"], 0.1, None, "prompt"
    )
    ollama_candidates = llm_cache._resolve_cache_key_candidates(
        None, "sys", "actuator", "ollama", ["m1", "m2"], 0.1, None, "prompt"
    )

    assert [c[2] for c in openai_candidates] == ["m1"]
    assert [c[2] for c in ollama_candidates] == ["m1", "m2"]
