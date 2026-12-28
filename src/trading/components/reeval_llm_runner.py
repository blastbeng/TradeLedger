"""Handles LLM chunk evaluation and final selection for symbol re-evaluation."""
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from src.config.settings import settings
from src.llm.cache import (
    MarketClosedError,
    compute_market_hash,
    estimate_tokens,
    get_cached_llm_response,
    is_market_session_active,
)
from src.llm.prompts import build_stock_selection_prompt, build_system_prompt, compact_prompt, build_stock_selection_messages, build_final_selection_messages
from src.strategies.llm_parser import parse_llm_json
from src.utils.macro_data import get_macro_economic_context

logger = logging.getLogger(__name__)


class _TokenBudgetSemaphore:
    """Asynchronous semaphore that limits concurrent token usage."""
    def __init__(self, budget: int):
        self._budget = budget
        self._used = 0
        self._cond = asyncio.Condition()

    async def acquire(self, tokens: int):
        async with self._cond:
            # If a single chunk exceeds the budget, cap it to the budget to avoid deadlock
            tokens = min(tokens, self._budget)
            while self._used + tokens > self._budget:
                try:
                    await self._cond.wait()
                except asyncio.CancelledError:
                    # Wake up other waiters in case the cancellation left the
                    # condition variable in an inconsistent state. No tokens
                    # were acquired, so no budget adjustment is needed.
                    self._cond.notify_all()
                    raise
            self._used += tokens

    async def release(self, tokens: int):
        async with self._cond:
            self._used -= tokens
            self._cond.notify_all()


class ReevalLLMRunner:
    """Runs LLM chunk evaluations and the final selection call for re-evaluation."""

    def __init__(self, engine, event_bus):
        self.engine = engine
        self.shared_state = engine.shared_state
        self.event_bus = event_bus

    async def evaluate_llm_chunks(
        self,
        sample_pairs: List[str],
        tickers: Dict[str, Dict[str, Any]],
        ohlcv_summary: Dict[str, Dict[str, Dict[str, Any]]],
        symbol_indicators: Dict[str, Dict[str, Any]],
        market_limits: Dict[str, Dict[str, float]],
        symbol_events: Dict[str, Dict[str, Any]],
        symbol_trend_scores: Dict[str, float],
        sentiment_trend: Dict[str, Optional[float]],
        correlation_matrix: Dict[str, Dict[str, float]],
        ohlcv_data: Dict[str, Dict[str, List[List]]],
        perf: Dict[str, Any],
        market_trend: Optional[Dict[str, Any]],
        session_info: dict,
        market_breadth: Dict[str, Any],
        trading_paused_bool: bool,
        symbol_tenure: Dict[str, float],
        symbol_max_tenure: Dict[str, Any],
        vix: Optional[float],
        trade_pattern_analysis: Dict[str, Any],
        min_viable_amount: float,
        base_balance: float,
        per_symbol_budget: float,
        auto_resume_note: str,
        effective_temp: float,
        btp_ytm: Optional[Dict[str, float]] = None,
        news_sentiment: Dict[str, Optional[Dict[str, Any]]] = None,
        is_user_forced: bool = False,
        reasoning_effort: str = "low",
        model_type: str = "actuator",
    ) -> List[Dict[str, Any]]:
        """Evaluate the shortlist in chunks using the LLM.

        Returns a list of parsed chunk result dicts.
        """
        # Fail-closed market gate: no LLM chunk calls outside pre-market/open.
        if not is_market_session_active():
            logger.info("Market closed; skipping symbol re-evaluation LLM chunk calls.")
            return []

        engine = self.engine
        system_prompt = compact_prompt(build_system_prompt(task_type="stock_selection"))

        CHUNK_SIZE = settings.LLM_CHUNK_SIZE
        chunk_results: List[Dict[str, Any]] = []
        chunks = [sample_pairs[i:i + CHUNK_SIZE] for i in range(0, len(sample_pairs), CHUNK_SIZE)]
        total_steps = 10 + len(chunks) + 2
        logger.info("Re-evaluation step 11/%d: Evaluating %d chunks of ~%d symbols each...", total_steps, len(chunks), CHUNK_SIZE)

        semaphore = asyncio.Semaphore(settings.LLM_CHUNK_CONCURRENCY_LIMIT)  # Limit concurrent chunk evaluations
        token_budget = getattr(settings, 'LLM_CHUNK_TOKEN_BUDGET', 40000)
        token_limiter = _TokenBudgetSemaphore(token_budget)  # Limit concurrent token usage to avoid rate limits

        async def _evaluate_chunk(chunk_idx: int, chunk_symbols: List[str], previous_chunk_results: List[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
            async with semaphore:
                chunk_set = set(chunk_symbols)

                # Filter per-symbol data to chunk symbols
                chunk_tickers = {s: tickers.get(s, {}) for s in chunk_symbols}
                chunk_ohlcv_summary = {s: ohlcv_summary.get(s, {}) for s in chunk_symbols if s in ohlcv_summary}
                chunk_symbol_indicators = {s: symbol_indicators.get(s, {}) for s in chunk_symbols if s in symbol_indicators}
                chunk_market_limits = {s: market_limits.get(s, {}) for s in chunk_symbols if s in market_limits}
                chunk_symbol_events = {s: symbol_events.get(s, {}) for s in chunk_symbols if s in symbol_events}
                chunk_symbol_trend_scores = {s: symbol_trend_scores.get(s, 0.0) for s in chunk_symbols}
                chunk_sentiment_trend = {s.split("/")[0]: sentiment_trend.get(s.split("/")[0]) for s in chunk_symbols if s.split("/")[0] in sentiment_trend}

                # Filter correlation matrix to chunk symbols
                chunk_corr = {}
                if correlation_matrix:
                    for sym_a, row in correlation_matrix.items():
                        if sym_a in chunk_set:
                            chunk_corr[sym_a] = {sym_b: v for sym_b, v in row.items() if sym_b in chunk_set}

                # Build chunk messages (system + user) for prompt caching
                # Pre-summarize news for the chunk to avoid synchronous LLM calls in prompt builder
                chunk_news_section = None
                if settings.NEWS_ENABLED:
                    try:
                        from src.llm.summarizer import summarize_text_async
                        from src.database import get_news_for_symbols
                        from src.llm.prompt_utils import _format_news_for_prompt
                        news_lines = []
                        symbols_to_check = chunk_symbols[:20]
                        batch_news = await asyncio.to_thread(get_news_for_symbols, symbols_to_check, settings.NEWS_CACHE_TTL_SECONDS)
                        for sym in symbols_to_check:
                            articles = batch_news.get(sym, [])
                            if articles:
                                # Cap per-symbol news to 3 articles: news is a secondary
                                # selection signal (full depth is re-fetched at evaluation time).
                                # 3 x ~60 chars each keeps the chunk prompt lean.
                                formatted = _format_news_for_prompt(articles[:3], max_articles=3)
                                news_lines.append(f"**{sym}**\n{formatted}")
                        if news_lines:
                            raw_news = "Recent news for candidate stocks:\n\n" + "\n\n".join(news_lines)
                            chunk_news_section = await summarize_text_async(
                                raw_news,
                                context="stock selection news",
                                max_length=1000,
                                force_primary_model=True,
                            )
                    except Exception as e:
                        logger.warning(f"Failed to pre-summarize news for chunk: {e}")

                # Build compact per-symbol sentiment summary for this chunk
                chunk_sentiment_lines = []
                for sym in chunk_symbols:
                    base = sym.split("/")[0] if "/" in sym else sym
                    agg = news_sentiment.get(base) if news_sentiment else None
                    if agg and agg.get("total_articles", 0) > 0:
                        chunk_sentiment_lines.append(
                            f"  {base}: compound={agg['avg_compound']:+.2f}, "
                            f"pos={agg['positive']}, neg={agg['negative']}, "
                            f"neu={agg['neutral']}, articles={agg['total_articles']}"
                        )
                chunk_sentiment_section = None
                if chunk_sentiment_lines:
                    chunk_sentiment_section = "Per-symbol news sentiment:\n" + "\n".join(chunk_sentiment_lines)

                chunk_messages = await asyncio.to_thread(
                    build_stock_selection_messages,
                    available_symbols=chunk_symbols,
                    current_symbols=self.shared_state.current_symbols,
                    max_symbols=engine.effective_max_symbols,
                    base_currency=engine.base_currency,
                    tickers=chunk_tickers,
                    base_balance=base_balance,
                    per_symbol_budget=per_symbol_budget,
                    market_limits=chunk_market_limits,
                    performance=perf,
                    ohlcv_summary=chunk_ohlcv_summary,
                    market_trend=market_trend,
                    symbol_indicators=chunk_symbol_indicators,
                    daily_pnl=perf["equity_curve"].get("daily_pnl"),
                    correlation_matrix=chunk_corr if chunk_corr else None,
                    session_info=session_info,
                    sentiment_trend=chunk_sentiment_trend,
                    trading_paused=trading_paused_bool,
                    open_positions=self.shared_state.positions,
                    symbol_tenure=symbol_tenure,
                    symbol_max_tenure=symbol_max_tenure,
                    trade_pattern_analysis=trade_pattern_analysis,
                    symbol_events=chunk_symbol_events,
                    symbol_trend_scores=chunk_symbol_trend_scores,
                    market_breadth=market_breadth,
                    min_viable_trade_amount=min_viable_amount,
                    btp_ytm=btp_ytm,
                    news_section=chunk_news_section,
                    macro_economic_context=get_macro_economic_context(),
                )
                if chunk_sentiment_section:
                    chunk_messages[-1]["content"] += "\n" + chunk_sentiment_section
                if auto_resume_note:
                    chunk_messages[-1]["content"] += "\n" + auto_resume_note
                if previous_chunk_results:
                    prev_stocks = []
                    for prev in previous_chunk_results:
                        for stock in prev.get("stocks", []):
                            if isinstance(stock, dict):
                                sym = stock.get('symbol', '')
                                reason = stock.get('reasoning', '')
                                prev_stocks.append(f"  {sym}: {reason}")
                    if prev_stocks:
                        chunk_messages[-1]["content"] += "\n\nPrevious chunk selections (for consistency):\n" + "\n".join(prev_stocks)
                # Keep prompt text for correction retries
                chunk_prompt = chunk_messages[-1]["content"]

                # Estimate tokens for this chunk to manage concurrent token budget
                chunk_tokens = sum(estimate_tokens(msg.get("content", "")) for msg in chunk_messages)
                await token_limiter.acquire(chunk_tokens)
                try:
                    # Build market snapshot for caching
                    chunk_market_snapshot = {
                        "chunk_idx": chunk_idx,
                        "available_pairs": chunk_symbols,
                        "tickers": chunk_tickers,
                        "ohlcv_data": {s: ohlcv_data.get(s, {}) for s in chunk_symbols},
                        "symbol_indicators": chunk_symbol_indicators,
                        "performance": perf,
                        "session_info": session_info,
                        "market_breadth": market_breadth,
                        "trading_paused": trading_paused_bool,
                        "open_positions": self.shared_state.positions,
                        "base_balance": base_balance,
                        "per_symbol_budget": per_symbol_budget,
                        "current_symbols": self.shared_state.current_symbols,
                    }
                    chunk_market_hash = compute_market_hash(chunk_market_snapshot)

                    # Call LLM for this chunk
                    chunk_response = None
                    max_retries = 2
                    for attempt in range(max_retries + 1):
                        try:
                            result = await asyncio.wait_for(
                                asyncio.to_thread(
                                    get_cached_llm_response,
                                    "", "", 300,
                                    market_hash=chunk_market_hash,
                                    model_type=model_type,
                                    temperature=effective_temp,
                                    messages=chunk_messages,
                                    request_type="symbol_reeval_chunk",
                                    force_primary_model=True,
                                    reasoning_effort=reasoning_effort,
                                ),
                                timeout=settings.LLM_TIMEOUT
                            )
                            chunk_response = result["response"]
                            break
                        except MarketClosedError as e:
                            # Fail-closed market gate: never retry and never log as
                            # an LLM failure — the market closing is expected.
                            logger.info(f"Chunk {chunk_idx + 1}/{len(chunks)} LLM call skipped: {e}")
                            return None
                        except asyncio.TimeoutError:
                            if attempt < max_retries:
                                logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)} LLM timed out (attempt {attempt + 1}). Retrying...")
                                await asyncio.sleep(5 * (attempt + 1))
                            else:
                                logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)} LLM timed out after all retries. Skipping.")
                        except Exception as e:
                            if attempt < max_retries:
                                logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)} LLM failed: {e}. Retrying...")
                                await asyncio.sleep(5 * (attempt + 1))
                            else:
                                logger.error(f"Chunk {chunk_idx + 1}/{len(chunks)} LLM failed after all retries: {type(e).__name__}: {e}")

                    if chunk_response:
                        try:
                            chunk_parsed = parse_llm_json(chunk_response)
                            logger.info("Chunk %d/%d: received %d symbol selections", chunk_idx + 1, len(chunks), len(chunk_parsed.get("stocks", [])))
                            return chunk_parsed
                        except ValueError:
                            logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)}: invalid JSON, retrying with correction.")
                            correction = (
                                "Your previous response was not valid JSON. "
                                "You MUST output ONLY a single JSON object, with no markdown fences, no explanations, no extra text. "
                                "Here is the original request:\n\n" + chunk_prompt
                            )
                            correction_messages = [
                                {"role": "system", "content": system_prompt},
                                {"role": "user", "content": compact_prompt(correction)},
                            ]
                            try:
                                correction_result = await asyncio.wait_for(
                                    asyncio.to_thread(
                                        get_cached_llm_response, "", "", 120,
                                        model_type=model_type, temperature=effective_temp,
                                        messages=correction_messages,
                                        request_type="symbol_reeval_chunk_retry",
                                        force_primary_model=True,
                                    ),
                                    timeout=settings.LLM_TIMEOUT
                                )
                                chunk_parsed = parse_llm_json(correction_result["response"])
                                logger.info("Chunk %d/%d: corrected, received %d selections", chunk_idx + 1, len(chunks), len(chunk_parsed.get("stocks", [])))
                                return chunk_parsed
                            except Exception as e:
                                logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)}: correction also failed: {e}")
                    else:
                        logger.warning(f"Chunk {chunk_idx + 1}/{len(chunks)}: no response, skipping.")

                    return None
                finally:
                    await token_limiter.release(chunk_tokens)

        tasks = [_evaluate_chunk(idx, chunk) for idx, chunk in enumerate(chunks)]
        results = await asyncio.gather(*tasks)
        chunk_results = [r for r in results if r is not None]
        return chunk_results

    async def run_final_selection_llm_call(
        self,
        chunk_results: List[Dict[str, Any]],
        sample_pairs: List[str],
        base_balance: float,
        per_symbol_budget: float,
        perf: Dict[str, Any],
        market_trend: Optional[Dict[str, Any]],
        session_info: dict,
        market_breadth: Dict[str, Any],
        full_market_breadth: Optional[Dict[str, Any]],
        trading_paused_bool: bool,
        symbol_tenure: Dict[str, float],
        symbol_max_tenure: Dict[str, Any],
        trade_pattern_analysis: Dict[str, Any],
        vix: Optional[float],
        min_viable_amount: float,
        market_limits: Dict[str, Dict[str, float]],
        available_timeframes_by_symbol: Dict[str, List[str]],
        auto_resume_note: str,
        effective_temp: float,
        news_sentiment: Dict[str, Optional[Dict[str, Any]]] = None,
        is_user_forced: bool = False,
        reasoning_effort: str = "low",
        model_type: str = "actuator",
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Run the final selection LLM call with retries.

        Returns (response, llm_provider, llm_model).
        On total failure, returns (None, None, None) — the caller falls back to
        previously tracked symbols or the composite-score fallback rather than
        an unconsolidated merge of per-chunk selections (which never saw the
        full shortlist or the global symbol budget and is therefore not a
        reviewed portfolio composition).
        """
        engine = self.engine

        # Fail-closed market gate: no final selection call outside pre-market/open.
        if not is_market_session_active():
            logger.info("Market closed; skipping final selection LLM call.")
            return None, None, None

        num_chunks = (len(sample_pairs) + settings.LLM_CHUNK_SIZE - 1) // settings.LLM_CHUNK_SIZE
        total_steps = 10 + num_chunks + 2
        logger.info("Re-evaluation step %d/%d: Calling LLM for final selection from %d chunk results...", total_steps - 1, total_steps, len(chunk_results))

        response = None
        llm_provider = None
        llm_model = None

        if not chunk_results:
            logger.warning("All chunk LLM calls failed. Will use fallback selection.")
        else:
            final_messages = await asyncio.to_thread(
                build_final_selection_messages,
                chunk_results=chunk_results,
                current_symbols=self.shared_state.current_symbols,
                max_symbols=engine.effective_max_symbols,
                base_currency=engine.base_currency,
                base_balance=base_balance,
                per_symbol_budget=per_symbol_budget,
                performance=perf,
                open_positions=self.shared_state.positions,
                market_breadth=market_breadth,
                full_market_breadth=full_market_breadth,
                market_trend=market_trend,
                session_info=session_info,
                trading_paused=trading_paused_bool,
                symbol_tenure=symbol_tenure,
                symbol_max_tenure=symbol_max_tenure,
                trade_pattern_analysis=trade_pattern_analysis,
                daily_pnl=perf["equity_curve"].get("daily_pnl"),
                min_viable_trade_amount=min_viable_amount,
                available_timeframes=settings.OHLCV_TIMEFRAMES,
                market_limits=market_limits,
                available_timeframes_by_symbol=available_timeframes_by_symbol,
                macro_economic_context=get_macro_economic_context(),
            )
            # Append per-symbol sentiment summary for symbols mentioned in chunk results
            if news_sentiment:
                sentiment_lines = []
                for chunk in chunk_results:
                    for stock in chunk.get("stocks", []):
                        if isinstance(stock, dict):
                            sym = stock.get("symbol", "")
                            base = sym.split("/")[0] if "/" in sym else sym
                            agg = news_sentiment.get(base)
                            if agg and agg.get("total_articles", 0) > 0:
                                sentiment_lines.append(
                                    f"  {base}: compound={agg['avg_compound']:+.2f}, "
                                    f"pos={agg['positive']}, neg={agg['negative']}, "
                                    f"articles={agg['total_articles']}"
                                )
                if sentiment_lines:
                    # Deduplicate while preserving order
                    seen = set()
                    unique_lines = []
                    for line in sentiment_lines:
                        sym_key = line.split(":")[0].strip()
                        if sym_key not in seen:
                            seen.add(sym_key)
                            unique_lines.append(line)
                    final_messages[-1]["content"] += "\nNews sentiment for selected symbols:\n" + "\n".join(unique_lines)
            if auto_resume_note:
                final_messages[-1]["content"] += "\n" + auto_resume_note

            max_retries = 2
            for attempt in range(max_retries + 1):
                try:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            get_cached_llm_response,
                            "", "", 300,
                            model_type=model_type,
                            temperature=effective_temp,
                            messages=final_messages,
                            request_type="symbol_reeval_final",
                            force_primary_model=True,
                            reasoning_effort=reasoning_effort,
                        ),
                        timeout=settings.LLM_TIMEOUT
                    )
                    response = result["response"]
                    llm_provider = result["provider"]
                    llm_model = result["model"]
                    break
                except MarketClosedError as e:
                    # Fail-closed market gate: no retry, not an LLM failure.
                    logger.info(f"Final selection LLM call skipped: {e}")
                    break
                except asyncio.TimeoutError:
                    if attempt < max_retries:
                        logger.warning(f"Final selection LLM timed out (attempt {attempt + 1}). Retrying...")
                        await asyncio.sleep(5 * (attempt + 1))
                    else:
                        logger.warning("Final selection LLM timed out after all retries.")
                except Exception as e:
                    if attempt < max_retries:
                        logger.warning(f"Final selection LLM failed: {e}. Retrying...")
                        await asyncio.sleep(5 * (attempt + 1))
                    else:
                        logger.error(f"Final selection LLM failed after all retries: {type(e).__name__}: {e}")

            # If the final consolidated call failed, do NOT promote unconsolidated
            # per-chunk merges: each chunk selected candidates without seeing the
            # full shortlist or the global symbol budget, so a raw merge is not a
            # reviewed portfolio composition. Leave response as None so the
            # caller proceeds to the tracked/composite fallback paths instead.

        return response, llm_provider, llm_model

    async def prepare_reeval_prompt_context(
        self,
        now: float,
        sample_pairs: List[str],
        ohlcv_data: Dict[str, Dict[str, List[List]]],
        sentiment_trend: Dict[str, Optional[float]],
        market_breadth: Dict[str, Any],
        is_rebalance: bool = False,
    ) -> Tuple[bool, Dict[str, float], Dict[str, Any], str, Dict[str, Dict[str, Dict[str, Any]]], float, str, str]:
        """Prepare context variables needed for the re-evaluation LLM prompts.

        Returns (trading_paused_bool, symbol_tenure, symbol_max_tenure,
                 auto_resume_note, ohlcv_summary, effective_temp).
        """
        engine = self.engine

        # Check if trading is currently paused
        trading_paused_raw = await asyncio.to_thread(engine.redis.get, "trading:paused")
        trading_paused_val = trading_paused_raw.decode() if isinstance(trading_paused_raw, bytes) else trading_paused_raw
        trading_paused_bool = trading_paused_val == "1"

        # Compute symbol tenure for the prompt
        symbol_tenure = {}
        for sym, first_seen in self.shared_state._symbol_first_seen.items():
            symbol_tenure[sym] = round(now - first_seen)

        # Compute current max tenure per symbol for the prompt
        symbol_max_tenure = {}
        for entry in self.shared_state.current_symbols:
            if 'max_tenure_hours' in entry:
                symbol_max_tenure[entry['symbol']] = entry['max_tenure_hours']

        # --- Warn if trading was recently auto-resumed ---
        auto_resume_note = ""
        last_auto_resume_raw = await asyncio.to_thread(engine.redis.get, "trading:last_auto_resume")
        if last_auto_resume_raw:
            try:
                last_auto_resume_ts = float(last_auto_resume_raw)
                seconds_since = now - last_auto_resume_ts
                if seconds_since < engine._symbol_reevaluation_interval * 2:
                    minutes_since = seconds_since / 60
                    auto_resume_note = (
                        f"\n**NOTE:** Trading was auto‑resumed {minutes_since:.1f} minutes ago after a pause. "
                        "Market conditions may not have changed significantly. "
                        "Consider whether conditions have actually improved enough to justify trading. "
                        "If you decide to pause again, set a longer `pause_duration_seconds` (e.g., 1800–7200) "
                        "to allow conditions to evolve; a very short pause will likely lead to the same outcome.\n"
                    )
            except (ValueError, TypeError):
                pass

        if is_rebalance:
            auto_resume_note += "\n**NOTE:** This is a periodic portfolio rebalance. Please re-evaluate all positions and rebalance the portfolio accordingly.\n"

        # Compute OHLCV summary for the prompt (do not pass raw candles to the LLM)
        ohlcv_summary = engine._symbol_reevaluator.shortlist_builder.compute_ohlcv_summary(ohlcv_data, sample_pairs)

        # Compute prompt complexity for temperature selection
        _st_values = [abs(v) for v in sentiment_trend.values() if v is not None]
        _st_mag = max(_st_values) if _st_values else None
        symbol_selection_complexity = engine._signal_processor.model_tier_manager.compute_prompt_complexity(
            num_candidates=len(sample_pairs),
            market_breadth=market_breadth,
            fear_greed=None,
            volatility_percentile=None,
            sentiment_trend_magnitude=_st_mag,
            conflicting_signals=False,
            is_critical=False,
        )
        # Determine model type dynamically based on complexity
        threshold = settings.LLM_MIND_MODEL_THRESHOLD + engine._signal_processor.model_tier_manager._get_dynamic_threshold_adjustment()
        model_type = "mind" if symbol_selection_complexity >= threshold else "actuator"
        
        effective_temp = engine._signal_processor.model_tier_manager._get_effective_temperature(model_type, symbol_selection_complexity)
        reasoning_effort = engine._signal_processor.model_tier_manager._compute_reasoning_effort(model_type, symbol_selection_complexity)

        return trading_paused_bool, symbol_tenure, symbol_max_tenure, auto_resume_note, ohlcv_summary, effective_temp, reasoning_effort, model_type
