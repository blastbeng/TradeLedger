"""MarketClosedError must be detected by exception type, not by message text.

The fail-closed market gate raises ``MarketClosedError`` from ``src.llm.cache``.
Callers must take the market-closed branch even when the exception message does
NOT contain the legacy text "Market is closed", and must not count it as an LLM
failure (no retry, no circuit-breaker increment, neutral sentiment).
"""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.llm.cache import MarketClosedError
from src.news.fetcher import _batch_analyze_sentiments
from src.trading.components.llm_step_manager import LLMStepManager

# Message deliberately does NOT contain "Market is closed".
GATE_MSG = "LLM gate: trading session inactive (gate closed)"


def _make_manager():
    sp = MagicMock(name="signal_processor")
    sp.engine = MagicMock(name="engine")
    sp.engine.shared_state = MagicMock(name="shared_state")
    sp.event_bus = MagicMock(name="event_bus")
    return LLMStepManager(sp)


def _step1a_kwargs():
    return dict(
        symbol="AAA.MI",
        display_symbol="AAA.MI",
        analysis_prompt="analyze this",
        system_prompt="system",
        market_hash="hash-1a",
        strategy_model_type="mind",
        effective_temp=0.2,
        current_price=10.0,
        rsi=50.0,
        macd_hist=0.1,
        is_critical=False,
        critical_reason=None,
        tf_seconds=3600,
    )


def _step1b_kwargs():
    return dict(
        symbol="AAA.MI",
        analysis_result={"action": "HOLD", "confidence": 0.4, "reasoning": "x"},
        ticker={"last": 10.0},
        current_price=10.0,
        atr=0.2,
        assigned_tf="1h",
        base_balance=1000.0,
        per_symbol_budget=100.0,
        min_order_amount=10.0,
        min_order_cost=2.0,
        remaining=500.0,
        portfolio_total_value=1000.0,
        portfolio_exposure_pct=10.0,
        portfolio_stop_risk_pct=1.0,
        portfolio_available_capital=500.0,
        max_port_exp=50.0,
        max_port_risk=2.0,
        global_risk_mult=1.0,
        min_stop_atr_mult=1.0,
        min_hold_time_mult=1.0,
        trading_paused=False,
        has_position=False,
        strategy_model_type="mind",
        effective_temp=0.2,
        market_snapshot={"price": 10.0},
        historical_backtest_results=None,
    )


@pytest.mark.asyncio
async def test_step1a_takes_market_closed_branch_by_exception_type():
    manager = _make_manager()
    mock_call = MagicMock(side_effect=MarketClosedError(GATE_MSG))

    with patch(
        "src.trading.components.llm_step_manager.get_cached_llm_response",
        mock_call,
    ), patch(
        "src.trading.components.llm_step_manager.record_llm_circuit_breaker_failure"
    ) as cb:
        result = await manager.run_step1a_llm_call(**_step1a_kwargs())

    assert result == (None, None, None, False, False)
    assert mock_call.call_count == 1  # no retry on the market-closed gate
    cb.assert_not_called()


@pytest.mark.asyncio
async def test_step1b_retries_take_market_closed_branch_by_exception_type():
    manager = _make_manager()
    calls = {"count": 0}

    def _llm(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            # First Step 1b call returns an unparseable response -> retry path.
            return {"response": "not-json", "provider": "p", "model": "m"}
        raise MarketClosedError(GATE_MSG)

    with patch(
        "src.trading.components.llm_step_manager.build_backtest_variants_prompt",
        return_value="variants prompt",
    ), patch(
        "src.trading.components.llm_step_manager.build_backtest_variants_messages",
        return_value=[{"role": "user", "content": "variants"}],
    ), patch(
        "src.trading.components.llm_step_manager.compute_market_hash",
        return_value="hash-1b",
    ), patch(
        "src.trading.components.llm_step_manager.get_cached_llm_response",
        side_effect=_llm,
    ), patch(
        "src.trading.components.llm_step_manager.record_llm_circuit_breaker_failure"
    ) as cb:
        signal, provider, model, is_fallback = await manager.run_step1b_llm_call(
            **_step1b_kwargs()
        )

    # retry (2nd call) + simpler retry (3rd call) both hit the market-closed gate
    assert calls["count"] == 3
    cb.assert_not_called()
    assert signal.action == "HOLD"
    # provenance of the first successful Step 1b call is preserved unchanged
    assert provider == "p" and model == "m"
    assert is_fallback is False
    assert signal.reasoning == "Failed to parse LLM Step 1b response after simpler retry"


@pytest.mark.asyncio
async def test_sentiment_batch_takes_market_closed_branch_by_exception_type():
    mock_llm = AsyncMock(side_effect=MarketClosedError(GATE_MSG))
    articles = [
        {"title": "t1", "summary": "s1", "url": "u1"},
        {"title": "t2", "summary": "s2", "url": "u2"},
    ]

    with patch(
        "src.news.fetcher.get_cached_llm_response_async", mock_llm
    ):
        await _batch_analyze_sentiments(articles)

    assert mock_llm.await_count == 1  # no lightweight retry when market closed
    for article in articles:
        assert article["sentiment"] == {"label": "neutral", "compound": 0.0}
