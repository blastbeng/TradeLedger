"""Unit tests for the in-process web session fallback store."""
from src.web.session_store import MemorySessionStore


def test_entries_expire_after_ttl():
    now = [1000.0]
    store = MemorySessionStore(time_fn=lambda: now[0])

    store.set("session:abc", "1", 10)
    assert store.get("session:abc") == "1"

    now[0] += 9.9
    assert store.get("session:abc") == "1"

    now[0] += 0.2
    assert store.get("session:abc") is None
    assert len(store) == 0


def test_entries_are_bounded_and_oldest_evicted():
    store = MemorySessionStore(max_entries=2, time_fn=lambda: 1000.0)

    store.set("a", "1", 10)
    store.set("b", "2", 10)
    store.set("c", "3", 10)

    assert store.get("a") is None
    assert store.get("b") == "2"
    assert store.get("c") == "3"
    assert len(store) == 2


def test_delete_removes_entries():
    store = MemorySessionStore(time_fn=lambda: 1000.0)
    store.set("session:abc", "1", 10)
    store.set("csrf:abc", "token", 10)

    assert store.delete("session:abc", "csrf:abc") == 2
    assert store.get("session:abc") is None
    assert store.get("csrf:abc") is None
    assert store.delete("missing") == 0
