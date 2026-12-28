"""In-process fallback storage for web session and CSRF tokens.

Redis is the primary session backend because it survives process restarts, but
it is an external service that may be temporarily unreachable. When Redis is
down the web layer must not silently accept a login whose session can never be
read back: that traps the dashboard in a 401/login-overlay loop. This module
provides a small, bounded, thread-safe TTL map used as a fallback so operators
can still authenticate (with valid credentials) while Redis is degraded.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


class MemorySessionStore:
    """Bounded, thread-safe key -> value store with per-entry TTL."""

    def __init__(self, max_entries: int = 1000, time_fn=time.monotonic):
        self._entries: dict = {}
        self._lock = threading.Lock()
        self._max_entries = max(1, max_entries)
        self._time = time_fn

    def set(self, key: str, value: str, ttl_seconds: float) -> None:
        now = self._time()
        with self._lock:
            self._prune(now)
            # Re-insert so the updated entry counts as the newest one.
            self._entries.pop(key, None)
            self._entries[key] = (value, now + ttl_seconds)
            while len(self._entries) > self._max_entries:
                oldest = next(iter(self._entries))
                del self._entries[oldest]

    def get(self, key: str) -> Optional[str]:
        now = self._time()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at <= now:
                del self._entries[key]
                return None
            return value

    def delete(self, *keys: str) -> int:
        with self._lock:
            removed = 0
            for key in keys:
                if self._entries.pop(key, None) is not None:
                    removed += 1
            return removed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            self._prune(self._time())
            return len(self._entries)

    def _prune(self, now: float) -> None:
        expired = [k for k, (_, expires_at) in self._entries.items() if expires_at <= now]
        for key in expired:
            del self._entries[key]
