"""Real web auth/CSRF tests (issue #15): no dependency override bypass.

Protected /api/v1/* routes must fail closed (503) when WEB_USERNAME/WEB_PASSWORD
are unset, unless WEB_AUTH_DISABLED=true is explicitly configured.
"""
import asyncio
import time
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.config.settings import settings
from src.web import app as web_app
from src.web.app import app, set_engine


class FakeRedis:
    """Minimal in-memory Redis covering the web app calls (sessions, CSRF, rate limit)."""

    def __init__(self):
        self.store = {}
        self.zsets = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value, ex=None):
        self.store[key] = value
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            removed += key in self.store
            self.store.pop(key, None)
        return removed

    def zremrangebyscore(self, key, min_score, max_score):
        return 0

    def zcard(self, key):
        return len(self.zsets.get(key, {}))

    def zadd(self, key, mapping):
        self.zsets.setdefault(key, {}).update(mapping)
        return len(mapping)

    def expire(self, key, seconds):
        return True


@pytest.fixture
def fake_redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(web_app, "get_redis_client", lambda: fake)
    monkeypatch.setattr(web_app, "_auth_disabled_warned", False)
    return fake


@pytest.fixture
def configure_auth(monkeypatch):
    def _set(username=None, password=None, disabled=False):
        monkeypatch.setattr(settings, "WEB_USERNAME", username)
        monkeypatch.setattr(settings, "WEB_PASSWORD", password)
        monkeypatch.setattr(settings, "WEB_AUTH_DISABLED", disabled)

    return _set


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_protected_route_fails_closed_without_credentials(client, fake_redis, configure_auth):
    configure_auth(None, None, False)

    response = client.get("/api/v1/config")

    assert response.status_code == 503
    assert "WEB_AUTH_DISABLED" in response.json()["detail"]


@pytest.mark.parametrize("username,password", [("admin", None), (None, "secret"), ("", "")])
def test_partial_credentials_fail_closed(client, fake_redis, configure_auth, username, password):
    configure_auth(username, password, False)

    assert client.get("/api/v1/config").status_code == 503


def test_csrf_dependency_fails_closed_without_credentials(client, fake_redis, configure_auth):
    configure_auth(None, None, False)

    response = client.post("/api/v1/logout")

    assert response.status_code == 503
    assert "WEB_AUTH_DISABLED" in response.json()["detail"]


def test_websocket_fails_closed_without_credentials(client, fake_redis, configure_auth):
    configure_auth(None, None, False)

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/v1/ws"):
            pass


def test_health_stays_public_without_credentials(client, configure_auth):
    configure_auth(None, None, False)
    set_engine(MagicMock())
    try:
        response = client.get("/health")
    finally:
        set_engine(None)

    assert response.status_code == 200
    assert response.text == "ok"


def test_explicit_opt_out_allows_unauthenticated(client, fake_redis, configure_auth, caplog):
    configure_auth(None, None, True)

    with caplog.at_level("WARNING"):
        response = client.get("/api/v1/config")

    assert response.status_code == 200
    assert any("WEB_AUTH_DISABLED" in rec.message for rec in caplog.records)


def test_login_does_not_accept_empty_credentials_even_when_disabled(client, fake_redis, configure_auth):
    configure_auth(None, None, True)

    response = client.post("/api/v1/login", json={"username": "", "password": ""})

    assert response.status_code == 401


def test_configured_auth_requires_session_cookie(client, fake_redis, configure_auth):
    configure_auth("admin", "secret", False)

    assert client.get("/api/v1/config").status_code == 401
    assert client.post("/api/v1/logout").status_code == 403


def test_login_cookie_and_csrf_flow(client, fake_redis, configure_auth):
    configure_auth("admin", "secret", False)

    bad = client.post("/api/v1/login", json={"username": "admin", "password": "wrong"})
    assert bad.status_code == 401

    login = client.post("/api/v1/login", json={"username": "admin", "password": "secret"})
    assert login.status_code == 200
    csrf_token = login.json()["csrf_token"]
    assert "session_token" in client.cookies
    assert "csrf_token" in client.cookies

    # Session cookie authorizes protected GET endpoints.
    assert client.get("/api/v1/config").status_code == 200

    # CSRF header is mandatory and must match the stored token.
    assert client.post("/api/v1/logout").status_code == 403
    assert client.post("/api/v1/logout", headers={"X-CSRF-Token": "bogus"}).status_code == 403

    ok = client.post("/api/v1/logout", headers={"X-CSRF-Token": csrf_token})
    assert ok.status_code == 200

    # Logout invalidated the session token.
    assert client.get("/api/v1/config").status_code == 401


def test_login_trims_surrounding_whitespace(client, fake_redis, configure_auth):
    configure_auth("admin", "secret", False)

    login = client.post("/api/v1/login", json={"username": " admin ", "password": " secret "})

    assert login.status_code == 200
    assert client.get("/api/v1/config").status_code == 200


def _set_cookie_headers(response):
    return [h.lower() for h in response.headers.get_list("set-cookie")]


def test_login_cookie_secure_attribute_is_configurable(client, fake_redis, configure_auth, monkeypatch):
    configure_auth("admin", "secret", False)

    monkeypatch.setattr(settings, "WEB_COOKIE_SECURE", False)
    plain = client.post("/api/v1/login", json={"username": "admin", "password": "secret"})
    assert plain.status_code == 200
    headers = _set_cookie_headers(plain)
    assert any(h.startswith("session_token=") for h in headers)
    assert any(h.startswith("csrf_token=") for h in headers)
    assert all("; secure" not in h for h in headers)

    monkeypatch.setattr(settings, "WEB_COOKIE_SECURE", True)
    secure = client.post("/api/v1/login", json={"username": "admin", "password": "secret"})
    assert secure.status_code == 200
    headers = _set_cookie_headers(secure)
    session_cookie = next(h for h in headers if h.startswith("session_token="))
    csrf_cookie = next(h for h in headers if h.startswith("csrf_token="))
    assert "; secure" in session_cookie
    assert "; secure" in csrf_cookie


def test_rate_limit_ignores_xff_by_default(client, fake_redis, configure_auth, monkeypatch):
    configure_auth(None, None, True)
    monkeypatch.setattr(settings, "WEB_TRUST_PROXY_HEADERS", False)

    response = client.get("/api/v1/config", headers={"X-Forwarded-For": "203.0.113.7"})

    assert response.status_code == 200
    per_client_keys = {k for k in fake_redis.zsets if k != "rate_limit:global"}
    assert "rate_limit:203.0.113.7" not in per_client_keys
    assert per_client_keys


def test_rate_limit_uses_xff_only_when_trusted_proxy_enabled(client, fake_redis, configure_auth, monkeypatch):
    configure_auth(None, None, True)
    monkeypatch.setattr(settings, "WEB_TRUST_PROXY_HEADERS", True)

    response = client.get(
        "/api/v1/config",
        headers={"X-Forwarded-For": "203.0.113.7, 10.0.0.1"},
    )

    assert response.status_code == 200
    assert "rate_limit:203.0.113.7" in fake_redis.zsets


def test_rate_limit_malformed_xff_falls_back_to_peer(client, fake_redis, configure_auth, monkeypatch):
    configure_auth(None, None, True)
    monkeypatch.setattr(settings, "WEB_TRUST_PROXY_HEADERS", True)

    response = client.get(
        "/api/v1/config",
        headers={"X-Forwarded-For": "not-an-ip"},
    )

    assert response.status_code == 200
    per_client_keys = {k for k in fake_redis.zsets if k != "rate_limit:global"}
    assert "rate_limit:testclient" in per_client_keys


@pytest.mark.parametrize(
    "bad_symbol",
    [
        "ENI%20MI",
        "!!!",
        "ENI.MI/EXTRA/JUNK",
        "A" * 40,
    ],
)
def test_simulate_rejects_invalid_symbols_before_engine_call(
    client, fake_redis, configure_auth, bad_symbol
):
    configure_auth(None, None, True)
    engine = MagicMock()
    set_engine(engine)
    try:
        backtest = client.post(f"/api/v1/simulate/backtest/{bad_symbol}")
        decision = client.post(f"/api/v1/simulate/decision/{bad_symbol}")
    finally:
        set_engine(None)

    assert backtest.status_code == 400
    assert decision.status_code == 400
    engine.simulate_backtest.assert_not_called()
    engine.simulate_decision.assert_not_called()


@pytest.mark.parametrize(
    "symbol,expected",
    [
        ("eni.mi", "ENI.MI"),
        ("SWDA.MI", "SWDA.MI"),
        ("IT0001234567", "IT0001234567"),
        ("IT0001234567/EUR", "IT0001234567/EUR"),
        ("BTC/USD", "BTC/USD"),
    ],
)
def test_simulate_accepts_valid_symbols_and_forwards_normalized(
    client, fake_redis, configure_auth, symbol, expected
):
    configure_auth(None, None, True)
    engine = MagicMock()
    engine.simulate_backtest = AsyncMock(return_value={"action": "HOLD"})
    engine.simulate_decision = AsyncMock(return_value={"action": "HOLD"})
    set_engine(engine)
    try:
        backtest = client.post(f"/api/v1/simulate/backtest/{symbol}")
        decision = client.post(f"/api/v1/simulate/decision/{symbol}")
    finally:
        set_engine(None)

    assert backtest.status_code == 200
    assert decision.status_code == 200
    engine.simulate_backtest.assert_awaited_once_with(expected)
    engine.simulate_decision.assert_awaited_once_with(expected)


def test_restart_schedules_graceful_shutdown_instead_of_sys_exit(
    client, fake_redis, configure_auth, monkeypatch
):
    configure_auth(None, None, True)
    calls = []
    monkeypatch.setattr(web_app, "_RESTART_SHUTDOWN_DELAY_SECONDS", 0.0)
    monkeypatch.setattr(web_app, "_request_graceful_shutdown", lambda: calls.append("sigterm"))
    set_engine(MagicMock())
    try:
        response = client.post("/api/v1/restart")
    finally:
        set_engine(None)

    assert response.status_code == 200
    assert response.json()["status"] == "restarting"
    deadline = time.time() + 2.0
    while not calls and time.time() < deadline:
        time.sleep(0.01)
    assert calls == ["sigterm"]


@pytest.mark.asyncio
async def test_track_background_task_retains_and_logs_failure(caplog):
    async def _fail():
        raise RuntimeError("boom")

    task = asyncio.create_task(_fail())
    web_app._track_background_task(task)
    try:
        assert task in web_app._background_tasks
        with caplog.at_level("ERROR", logger=web_app.logger.name):
            await asyncio.wait({task})
            await asyncio.sleep(0)
    finally:
        web_app._background_tasks.discard(task)

    assert task not in web_app._background_tasks
    assert any("Background web task failed" in record.message for record in caplog.records)


class BrokenRedis:
    """Redis double that raises on session/CSRF operations (outage) but keeps the rate limiter working."""

    def get(self, *args, **kwargs):
        raise ConnectionError("redis unavailable")

    def set(self, *args, **kwargs):
        raise ConnectionError("redis unavailable")

    def delete(self, *args, **kwargs):
        raise ConnectionError("redis unavailable")

    def zremrangebyscore(self, *args, **kwargs):
        return 0

    def zcard(self, *args, **kwargs):
        return 0

    def zadd(self, *args, **kwargs):
        return 1

    def expire(self, *args, **kwargs):
        return True


def test_login_and_session_work_when_redis_marked_unavailable(
    client, fake_redis, configure_auth, monkeypatch
):
    """A Redis outage must not trap the UI in a 401/login loop."""
    import src.utils.redis_client as redis_client_module

    configure_auth("admin", "secret", False)
    web_app._memory_sessions.clear()
    monkeypatch.setattr(redis_client_module, "_redis_available", False)

    login = client.post("/api/v1/login", json={"username": "admin", "password": "secret"})
    assert login.status_code == 200
    csrf_token = login.json()["csrf_token"]
    assert fake_redis.store == {}  # Redis was bypassed while unavailable

    assert client.get("/api/v1/config").status_code == 200
    assert client.post("/api/v1/logout", headers={"X-CSRF-Token": csrf_token}).status_code == 200
    assert client.get("/api/v1/config").status_code == 401


def test_login_falls_back_to_memory_when_redis_raises(client, configure_auth, monkeypatch):
    configure_auth("admin", "secret", False)
    web_app._memory_sessions.clear()
    monkeypatch.setattr(web_app, "get_redis_client", lambda: BrokenRedis())

    login = client.post("/api/v1/login", json={"username": "admin", "password": "secret"})
    assert login.status_code == 200
    csrf_token = login.json()["csrf_token"]

    assert client.get("/api/v1/config").status_code == 200
    assert client.post("/api/v1/logout", headers={"X-CSRF-Token": csrf_token}).status_code == 200
    assert client.get("/api/v1/config").status_code == 401
