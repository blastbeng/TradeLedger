import sys
import os
import pytest
from unittest.mock import patch, MagicMock

# Add the project root to sys.path so tests can import the `src` module
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

_DB_POOL_GUARD = None


def pytest_sessionstart(session):
    """Stop ``src.database`` from opening a real PostgreSQL pool during tests.

    When DB_* env vars are present (e.g. in CI), importing ``src.database``
    constructs a real ``ConnectionPool(open=True)`` during test collection,
    before any fixture can mock it. Patch the pool class for the session so
    unit tests never connect to PostgreSQL.
    """
    global _DB_POOL_GUARD
    try:
        import psycopg_pool
    except ImportError:
        return
    _DB_POOL_GUARD = patch.object(
        psycopg_pool, "ConnectionPool", MagicMock(name="ConnectionPool")
    )
    _DB_POOL_GUARD.start()


def pytest_sessionfinish(session, exitstatus):
    global _DB_POOL_GUARD
    if _DB_POOL_GUARD is not None:
        _DB_POOL_GUARD.stop()
        _DB_POOL_GUARD = None


@pytest.fixture(autouse=True)
def mock_external_services(monkeypatch):
    """Mock Redis and Database globally to prevent real connections during tests.

    Many modules import ``get_redis_client`` (and ``is_redis_available``) by
    value at import time, so patching the attribute on ``src.utils.redis_client``
    alone does not intercept them. Instead, inject a mocked singleton into the
    module globals (all by-value references to the original function read those),
    mark Redis available, and patch ``redis.Redis`` itself so direct
    construction cannot reach the network either.
    """
    import redis as redis_module
    import src.utils.redis_client as redis_client_module

    fake_redis = MagicMock(name="mock_redis_client")
    monkeypatch.setattr(redis_client_module, "_redis_client", fake_redis)
    monkeypatch.setattr(redis_client_module, "_redis_available", True)

    fake_redis_cls = MagicMock(name="redis.Redis")
    monkeypatch.setattr(redis_module, "Redis", fake_redis_cls)

    with patch("src.database.get_connection", return_value=MagicMock()):
        yield fake_redis
