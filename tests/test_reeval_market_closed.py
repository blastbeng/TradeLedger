"""Fail-closed market-closed gate tests for re-evaluation components.

When the market is closed (outside pre-market/open) re-evaluation must not
trigger, must not call the LLM, and must not retry/alert on MarketClosedError.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm.cache import MarketClosedError
from src.trading.components.reeval_llm_runner import ReevalLLMRunner
from src.trading.components.reeval_market_condition_monitor import ReevalMarketConditionMonitor
from src.trading.components.symbol_reevaluator import SymbolReevaluator


def _final_selection_kwargs():
    return dict(
        chunk_results=[{"stocks": []}],
        sample_pairs=["AAA/EUR"],
        base_balance=100.0,
        per_symbol_budget=100.0,
        perf={"equity_curve": {"daily_pnl": 0.0}},
        market_trend=None,
        session_info={},
        market_breadth={},
        full_market_breadth=None,
        trading_paused_bool=False,
        symbol_tenure={},
        symbol_max_tenure={},
        trade_pattern_analysis={},
        vix=None,
        min_viable_amount=1.0,
        market_limits={},
        available_timeframes_by_symbol={},
        auto_resume_note="",
        effective_temp=0.1,
    )


@pytest.mark.asyncio
async def test_market_condition_monitor_skips_trigger_when_market_closed():
    engine = MagicMock()
    event_bus = MagicMock()
    monitor = ReevalMarketConditionMonitor(engine, event_bus)

    with patch(
        "src.trading.components.reeval_market_condition_monitor.is_llm_active_now",
        new=AsyncMock(return_value=False),
    ):
        await monitor.check_market_conditions()

    engine.redis.get.assert_not_called()
    engine.notifier.send_notification.assert_not_called()


@pytest.mark.asyncio
async def test_evaluate_llm_chunks_skips_when_market_closed():
    engine = MagicMock()
    runner = ReevalLLMRunner(engine, MagicMock())

    with patch(
        "src.trading.components.reeval_llm_runner.is_market_session_active",
        return_value=False,
    ), patch(
        "src.trading.components.reeval_llm_runner.get_cached_llm_response",
    ) as mock_llm:
        results = await runner.evaluate_llm_chunks(
            sample_pairs=["AAA/EUR"],
            tickers={},
            ohlcv_summary={},
            symbol_indicators={},
            market_limits={},
            symbol_events={},
            symbol_trend_scores={},
            sentiment_trend={},
            correlation_matrix={},
            ohlcv_data={},
            perf={},
            market_trend=None,
            session_info={},
            market_breadth={},
            trading_paused_bool=False,
            symbol_tenure={},
            symbol_max_tenure={},
            vix=None,
            trade_pattern_analysis={},
            min_viable_amount=0.0,
            base_balance=0.0,
            per_symbol_budget=0.0,
            auto_resume_note="",
            effective_temp=0.0,
        )

    assert results == []
    mock_llm.assert_not_called()


@pytest.mark.asyncio
async def test_final_selection_skips_when_market_closed():
    engine = SimpleNamespace(
        effective_max_symbols=1,
        base_currency="EUR",
        shared_state=SimpleNamespace(current_symbols=[], positions={}),
    )
    runner = ReevalLLMRunner(engine, MagicMock())

    with patch(
        "src.trading.components.reeval_llm_runner.is_market_session_active",
        return_value=False,
    ), patch(
        "src.trading.components.reeval_llm_runner.get_cached_llm_response",
    ) as mock_llm:
        result = await runner.run_final_selection_llm_call(**_final_selection_kwargs())

    assert result == (None, None, None)
    mock_llm.assert_not_called()


@pytest.mark.asyncio
async def test_final_selection_does_not_retry_market_closed_error():
    engine = SimpleNamespace(
        effective_max_symbols=1,
        base_currency="EUR",
        shared_state=SimpleNamespace(current_symbols=[], positions={}),
    )
    runner = ReevalLLMRunner(engine, MagicMock())
    calls = {"count": 0}

    def _raise_market_closed(*args, **kwargs):
        calls["count"] += 1
        raise MarketClosedError("Market is closed: LLM calls are disabled (test).")

    sleep_mock = AsyncMock()
    with patch(
        "src.trading.components.reeval_llm_runner.is_market_session_active",
        return_value=True,
    ), patch(
        "src.trading.components.reeval_llm_runner.build_final_selection_messages",
        return_value=[{"role": "user", "content": "prompt"}],
    ), patch(
        "src.trading.components.reeval_llm_runner.get_cached_llm_response",
        side_effect=_raise_market_closed,
    ), patch(
        "src.trading.components.reeval_llm_runner.asyncio.sleep",
        new=sleep_mock,
    ):
        result = await runner.run_final_selection_llm_call(**_final_selection_kwargs())

    assert result == (None, None, None)
    assert calls["count"] == 1
    sleep_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_reevaluate_symbols_skips_when_market_closed():
    engine = SimpleNamespace(event_bus=MagicMock(), notifier=MagicMock())
    reevaluator = SymbolReevaluator.__new__(SymbolReevaluator)
    reevaluator.engine = engine

    with patch(
        "src.trading.components.symbol_reevaluator.is_llm_active_now",
        new=AsyncMock(return_value=False),
    ):
        await reevaluator.reevaluate_symbols_impl(force=True)

    engine.notifier.send_notification.assert_not_called()
