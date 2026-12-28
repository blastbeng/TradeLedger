"""Regression tests for the per-position ``_selling`` guard in OrderExecutor.

The guard must only be set once every early-return guard (market-open check,
symbol-format check) has passed; otherwise an aborted SELL leaves the flag
stuck True and silently drops all later SELL/exit attempts for that symbol.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.strategies.base import Signal
from src.trading.components.order_executor import OrderExecutor


class FakeRedis:
    """Minimal in-memory Redis stub (no sockets)."""

    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def delete(self, key):
        return self.store.pop(key, None) is not None


def _make_executor(market_open):
    shared_state = SimpleNamespace(
        positions={"TEST/MI": {"amount": 10, "timeframe": "1d"}},
        queued_orders=[],
        _state_dirty=False,
        _cycle_spent=0.0,
    )
    shared_state._positions_lock = asyncio.Lock()
    shared_state._queued_orders_lock = asyncio.Lock()
    shared_state._cycle_spent_lock = asyncio.Lock()

    engine = MagicMock()
    engine.shared_state = shared_state
    engine.redis = FakeRedis()
    engine.notifier = AsyncMock()
    engine._market_data_manager.get_stock_name = AsyncMock(return_value=None)
    engine._is_market_open = AsyncMock(side_effect=lambda: market_open["value"])
    engine._get_cached_balance = AsyncMock(return_value=1000.0)

    event_bus = MagicMock()
    event_bus.subscribe = MagicMock()
    event_bus.request = AsyncMock()

    return OrderExecutor(engine, event_bus), shared_state


@pytest.mark.asyncio
async def test_sell_skipped_while_closed_does_not_block_later_sell():
    market_open = {"value": False}
    executor, shared_state = _make_executor(market_open)
    signal = Signal(action="SELL", confidence=1.0, reasoning="test")

    # First attempt: market closed -> early return, no order dispatched.
    await executor.execute_signal("TEST/MI", signal, timeframe="1d", exit_reason="stop_loss")
    executor.event_bus.request.assert_not_awaited()
    assert not shared_state.positions["TEST/MI"].get("_selling")

    # Second attempt: market open -> must be executed, not skipped as "already selling".
    market_open["value"] = True
    await executor.execute_signal("TEST/MI", signal, timeframe="1d", exit_reason="stop_loss")
    executor.event_bus.request.assert_awaited_once()
    assert executor.event_bus.request.await_args.args[0] == "execute_sell"
    assert shared_state.positions["TEST/MI"]["_selling"] is True


@pytest.mark.asyncio
async def test_invalid_symbol_early_return_does_not_set_selling_flag():
    market_open = {"value": True}
    executor, shared_state = _make_executor(market_open)
    signal = Signal(action="SELL", confidence=1.0, reasoning="test")
    # Position persisted under a malformed symbol key (no base/quote separator).
    shared_state.positions["NOVALIDSLASH"] = {"amount": 10, "timeframe": "1d"}

    await executor.execute_signal("NOVALIDSLASH", signal, timeframe="1d", exit_reason="manual_sell")
    executor.event_bus.request.assert_not_awaited()
    assert not shared_state.positions["NOVALIDSLASH"].get("_selling")


@pytest.mark.asyncio
async def test_selling_guard_still_prevents_duplicate_sell_when_set():
    market_open = {"value": True}
    executor, shared_state = _make_executor(market_open)
    shared_state.positions["TEST/MI"]["_selling"] = True
    signal = Signal(action="SELL", confidence=1.0, reasoning="test")

    await executor.execute_signal("TEST/MI", signal, timeframe="1d", exit_reason="stop_loss")
    executor.event_bus.request.assert_not_awaited()
    assert shared_state.positions["TEST/MI"]["_selling"] is True
