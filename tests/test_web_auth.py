"""Real web auth/CSRF tests (issue #15): no dependency override bypass.

Protected /api/v1/* routes must fail closed (503) when WEB_USERNAME/WEB_PASSWORD
are unset, unless WEB_AUTH_DISABLED=true is explicitly configured.
"""
from unittest.mock import MagicMock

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
