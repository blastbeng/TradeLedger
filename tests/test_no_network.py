"""Guarantee unit tests never open real Redis/PostgreSQL network connections.

Modules that do ``from src.utils.redis_client import get_redis_client`` bind the
function at import time, so patching the module attribute alone does not
intercept them. The autouse fixture in ``conftest.py`` injects a mocked
singleton and patches ``redis.Redis``; these tests prove the by-value imports
no longer reach the network (issue #16).
"""
import socket
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def block_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("real network connection attempted during unit test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def test_by_value_redis_imports_use_mock_without_network(block_network):
    from src.exchanges import asset_discovery
    from src.llm import cache
    from src.news import fetcher
    from src.utils import macro_data
    from src.utils.redis_client import get_redis_client

    for module in (asset_discovery, cache, fetcher, macro_data):
        client = module.get_redis_client()
        assert isinstance(client, MagicMock), (
            f"{module.__name__}.get_redis_client returned non-mock client {client!r}"
        )
        # A real client would attempt a socket connection on ping().
        client.ping()

    assert get_redis_client() is not None
    assert get_redis_client().ping() is not None


def test_direct_redis_construction_is_patched(block_network, monkeypatch):
    import src.utils.redis_client as redis_client_module

    redis = __import__("redis")
    monkeypatch.setattr(redis_client_module, "_redis_client", None)
    client = redis_client_module.get_redis_client()
    assert isinstance(client, MagicMock)
    client.ping()


def test_redis_availability_by_value_import_is_true(block_network):
    from src.trading.components.background_task_manager import is_redis_available as bg_available
    from src.trading.components.risk_manager import is_redis_available as risk_available

    assert bg_available() is True
    assert risk_available() is True


def test_database_connections_are_mocked(block_network):
    from src.database import get_connection, get_connection_ctx

    assert isinstance(get_connection(), MagicMock)
    with get_connection_ctx() as conn:
        assert isinstance(conn, MagicMock)
