"""Tolerant JSON extraction on LLM decision / re-evaluation paths (#26).

OpenAI-compatible providers routinely wrap JSON in markdown fences or prefix a
sentence. Raw ``json.loads`` turned those valid answers into parse failures
(retries, circuit-breaker failures, fallback HOLD). These tests pin that:

* fenced / prose-prefixed responses now parse at every affected site;
* any payload that was already valid keeps its exact shape (JSON arrays are
  still arrays, non-dict payloads are still rejected where they were before);
* a bare non-JSON response still fails closed / triggers the existing retry.
"""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.config.settings import settings
from src.strategies.llm_parser import parse_llm_json
from src.trading.components.pause_resume_manager import PauseResumeManager
from src.trading.components.reeval_llm_runner import ReevalLLMRunner
from src.trading.components.reeval_response_processor import ReevalResponseProcessor
from src.trading.components.signal_processor import SignalProcessor
from src.trading.components.symbol_reevaluator import ReevalContext, SymbolReevaluator

FENCED = '```json\n{"stocks": [{"symbol": "AAA.MI", "timeframe": "1d"}], "action": "BUY"}\n```'
PREFIXED = 'Ecco la risposta:\n{"stocks": [{"symbol": "AAA.MI", "timeframe": "1d"}], "action": "BUY"}'
GARBAGE = "Sorry, I cannot answer right now."


# ---------- parse_llm_json ----------

def test_parse_llm_json_keeps_plain_object_and_array_shapes():
    assert parse_llm_json('{"a": 1}') == {"a": 1}
    assert parse_llm_json('[{"symbol": "AAA.MI"}]') == [{"symbol": "AAA.MI"}]


def test_parse_llm_json_accepts_fenced_and_prose_prefixed():
    assert parse_llm_json(FENCED)["action"] == "BUY"
    assert parse_llm_json(PREFIXED)["action"] == "BUY"


def test_parse_llm_json_raises_value_error_when_no_json():
    with pytest.raises(ValueError):
        parse_llm_json(GARBAGE)


# ---------- signal_processor._parse_analysis_response ----------

def test_signal_processor_analysis_parses_fenced_and_prefixed():
    for raw in (FENCED, PREFIXED):
        parsed = SignalProcessor._parse_analysis_response(raw)
        assert parsed is not None
        assert parsed["action"] == "BUY"


def test_signal_processor_analysis_still_rejects_garbage_and_arrays():
    assert SignalProcessor._parse_analysis_response(GARBAGE) is None
    # A bare JSON array was rejected before (not a dict) and must stay rejected.
    assert SignalProcessor._parse_analysis_response('[{"action": "BUY", "confidence": 0.9}]') is None


# ---------- reeval_response_processor.parse_and_validate_symbols ----------

def _response_processor():
    engine = MagicMock()
    engine._normalize_llm_symbol = MagicMock(side_effect=lambda sym, pairs: sym)
    engine._is_excluded = MagicMock(return_value=False)
    return ReevalResponseProcessor(engine, MagicMock())


def test_reeval_response_processor_parses_fenced_response():
    tf = settings.OHLCV_TIMEFRAMES[0]
    proc = _response_processor()
    response = '```json\n{"stocks": [{"symbol": "AAA.MI", "timeframe": "%s"}]}\n```' % tf
    result = proc.parse_and_validate_symbols(response, ["AAA.MI/EUR"], {"AAA.MI": {tf: [[1, 2, 3]]}})
    assert result == [{"symbol": "AAA.MI", "timeframe": tf}]


def test_reeval_response_processor_keeps_array_and_rejects_garbage():
    tf = settings.OHLCV_TIMEFRAMES[0]
    proc = _response_processor()
    ohlcv = {"AAA.MI": {tf: [[1, 2, 3]]}}
    assert proc.parse_and_validate_symbols(
        json.dumps([{"symbol": "AAA.MI", "timeframe": tf}]), ["AAA.MI/EUR"], ohlcv
    ) == [{"symbol": "AAA.MI", "timeframe": tf}]
    assert proc.parse_and_validate_symbols(GARBAGE, ["AAA.MI/EUR"], ohlcv) is None


# ---------- reeval_llm_runner.evaluate_llm_chunks ----------

def _chunk_kwargs():
    return dict(
        sample_pairs=["AAA.MI/EUR"],
        tickers={},
        ohlcv_summary={},
        symbol_indicators={},
        market_limits={},
        symbol_events={},
        symbol_trend_scores={},
        sentiment_trend={},
        correlation_matrix={},
        ohlcv_data={},
        perf={"equity_curve": {"daily_pnl": 0.0}},
        market_trend=None,
        session_info={},
        market_breadth={},
        trading_paused_bool=False,
        symbol_tenure={},
        symbol_max_tenure={},
        vix=None,
        trade_pattern_analysis={},
        min_viable_amount=1.0,
        base_balance=100.0,
        per_symbol_budget=100.0,
        auto_resume_note="",
        effective_temp=0.1,
    )


def _chunk_runner():
    engine = SimpleNamespace(
        effective_max_symbols=1,
        base_currency="EUR",
        shared_state=SimpleNamespace(current_symbols=[], positions={}),
    )
    return ReevalLLMRunner(engine, MagicMock())


def _chunk_patches(llm_side_effect):
    return (
        patch("src.trading.components.reeval_llm_runner.is_market_session_active", return_value=True),
        patch("src.trading.components.reeval_llm_runner.build_system_prompt", return_value="sys"),
        patch("src.trading.components.reeval_llm_runner.compact_prompt", side_effect=lambda s: s),
        patch(
            "src.trading.components.reeval_llm_runner.build_stock_selection_messages",
            return_value=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
        ),
        patch("src.trading.components.reeval_llm_runner.get_macro_economic_context", return_value=None),
        patch("src.trading.components.reeval_llm_runner.get_cached_llm_response", side_effect=llm_side_effect),
    )


@pytest.mark.asyncio
async def test_reeval_chunk_accepts_fenced_json(monkeypatch):
    monkeypatch.setattr(settings, "NEWS_ENABLED", False)
    runner = _chunk_runner()
    patches = _chunk_patches(MagicMock(return_value={"response": FENCED, "provider": "p", "model": "m"}))
    for p in patches[:-1]:
        p.start()
    try:
        with patches[-1] as mock_llm:
            results = await runner.evaluate_llm_chunks(**_chunk_kwargs())
    finally:
        for p in patches[:-1]:
            p.stop()

    assert results == [{"stocks": [{"symbol": "AAA.MI", "timeframe": "1d"}], "action": "BUY"}]
    assert mock_llm.call_count == 1  # no correction retry needed


@pytest.mark.asyncio
async def test_reeval_chunk_garbage_still_retries_then_skips(monkeypatch):
    monkeypatch.setattr(settings, "NEWS_ENABLED", False)
    runner = _chunk_runner()
    patches = _chunk_patches(MagicMock(return_value={"response": GARBAGE, "provider": "p", "model": "m"}))
    for p in patches[:-1]:
        p.start()
    try:
        with patches[-1] as mock_llm:
            results = await runner.evaluate_llm_chunks(**_chunk_kwargs())
    finally:
        for p in patches[:-1]:
            p.stop()

    assert results == []
    assert mock_llm.call_count == 2  # correction attempt on top of the original call


# ---------- symbol_reevaluator.process_llm_response ----------

def _reevaluator():
    engine = MagicMock()
    engine.effective_max_symbols = 1
    engine.max_symbols = 1
    engine.shared_state = SimpleNamespace(current_symbols=[], positions={})
    engine.notifier = MagicMock()
    engine.notifier.send_notification = AsyncMock()
    engine._normalize_llm_symbol = MagicMock(side_effect=lambda sym, pairs: sym)
    engine._is_excluded = MagicMock(return_value=False)

    reeval = SymbolReevaluator.__new__(SymbolReevaluator)
    reeval.engine = engine
    reeval.shared_state = engine.shared_state
    reeval.event_bus = MagicMock()
    reeval.response_processor = ReevalResponseProcessor(engine, reeval.event_bus)
    reeval.config_manager = MagicMock()
    reeval.config_manager.store_llm_decided_parameters = AsyncMock()
    reeval.shortlist_builder = MagicMock()
    reeval.shortlist_builder.update_current_symbols = AsyncMock()
    reeval.pause_resume_manager = MagicMock()
    reeval.pause_resume_manager.handle_pause_resume_and_risk_multiplier = AsyncMock(return_value=(None, "", None))
    reeval.post_selection_manager = MagicMock()
    reeval.notifier = MagicMock()
    reeval.notifier.build_and_send_reeval_notification = AsyncMock()
    return reeval


def _ctx(response):
    tf = settings.OHLCV_TIMEFRAMES[0]
    return ReevalContext(
        response=response,
        effective_temp=0.1,
        old_symbols=[],
        sample_pairs=["AAA.MI/EUR"],
        ohlcv_data={"AAA.MI": {tf: [[1, 2, 3]]}},
        trading_paused_bool=False,
    )


@pytest.mark.asyncio
async def test_symbol_reevaluator_parses_fenced_json_without_retry():
    reeval = _reevaluator()
    reeval.response_processor.retry_json_parsing = AsyncMock(return_value=(None, None, None))
    ctx = _ctx(FENCED)

    await reeval.process_llm_response(ctx)

    reeval.response_processor.retry_json_parsing.assert_not_awaited()
    assert ctx.parsed.get("stocks") == [{"symbol": "AAA.MI", "timeframe": "1d"}]
    reeval.config_manager.store_llm_decided_parameters.assert_awaited_once()


@pytest.mark.asyncio
async def test_symbol_reevaluator_garbage_still_triggers_retry():
    reeval = _reevaluator()
    reeval.response_processor.retry_json_parsing = AsyncMock(return_value=(None, None, None))
    ctx = _ctx(GARBAGE)

    await reeval.process_llm_response(ctx)

    reeval.response_processor.retry_json_parsing.assert_awaited_once()
    assert ctx.parsed == {}
    reeval.config_manager.store_llm_decided_parameters.assert_not_awaited()


# ---------- pause_resume_manager.check_pause_resume_decision ----------

def _pause_manager():
    engine = MagicMock()
    engine._symbol_reeval_lock = asyncio.Lock()
    engine.redis = MagicMock()
    engine.redis.incr = MagicMock(return_value=1)
    engine.redis.expire = MagicMock(return_value=True)
    engine.redis.delete = MagicMock(return_value=True)
    engine.notifier = MagicMock()
    engine.notifier.send_notification = AsyncMock()
    engine.config_service = MagicMock()
    engine.config_service.get_config = AsyncMock(return_value=None)
    engine._set_global_risk_multiplier = AsyncMock()
    engine._is_market_open = AsyncMock(return_value=True)
    engine._reeval_trigger = MagicMock()
    engine._market_data_manager = MagicMock()
    engine._market_data_manager._get_quotes_async = AsyncMock(return_value={})

    sp = MagicMock()
    sp.engine = engine
    sp.event_bus = MagicMock()
    sp.event_bus.request = AsyncMock(
        return_value={"equity_curve": {"daily_pnl": 0.0, "total_pnl": 0.0, "consecutive_losses": 0, "drawdown_pct": 0.0}}
    )
    engine.event_bus = sp.event_bus
    sp.model_tier_manager = MagicMock()
    sp.model_tier_manager.compute_prompt_complexity = MagicMock(return_value=0.1)
    sp.model_tier_manager._get_effective_temperature = MagicMock(return_value=0.2)
    sp.model_tier_manager._compute_reasoning_effort = MagicMock(return_value=0)

    shared_state = MagicMock()
    shared_state._market_breadth = None
    shared_state.positions = {}
    engine.shared_state = shared_state

    m = PauseResumeManager.__new__(PauseResumeManager)
    m.sp = sp
    m.engine = engine
    m.shared_state = shared_state
    m.event_bus = sp.event_bus

    def get(key):
        return {
            "trading:paused": b"1",
            "trading:pause_source": b"llm",
            "trading:pause_reason": b"test",
            "market:breadth:full": None,
            "trading:pause:keep_count": None,
            "trading:last_auto_resume": None,
            "trading:llm_pause_time": None,
        }.get(key)

    engine.redis.get = MagicMock(side_effect=get)
    return m, engine


@pytest.mark.asyncio
async def test_pause_resume_parses_fenced_json_decision():
    m, engine = _pause_manager()
    response = {
        "response": '```json\n{"resume_trading": true, "reason": "fenced ok"}\n```',
        "provider": "p",
        "model": "m",
    }
    with patch("src.trading.components.pause_resume_manager.get_cached_llm_response", return_value=response), \
         patch("src.trading.components.pause_resume_manager.compute_market_hash", return_value="h"), \
         patch("src.utils.pause_utils.clear_trading_pause_keys") as clear_keys:
        await m.check_pause_resume_decision()

    clear_keys.assert_called_once()
    engine._reeval_trigger.set.assert_called_once()


@pytest.mark.asyncio
async def test_pause_resume_garbage_response_stays_paused_fail_closed():
    m, engine = _pause_manager()
    response = {"response": GARBAGE, "provider": "p", "model": "m"}
    with patch("src.trading.components.pause_resume_manager.get_cached_llm_response", return_value=response), \
         patch("src.trading.components.pause_resume_manager.compute_market_hash", return_value="h"), \
         patch("src.utils.pause_utils.clear_trading_pause_keys") as clear_keys:
        await m.check_pause_resume_decision()

    clear_keys.assert_not_called()
    engine._reeval_trigger.set.assert_not_called()
    engine.redis.incr.assert_called_with("trading:pause:llm_fail_count")
    notifier_msgs = [c.args[0] for c in engine.notifier.send_notification.await_args_list]
    assert any("fail-closed" in msg for msg in notifier_msgs)
