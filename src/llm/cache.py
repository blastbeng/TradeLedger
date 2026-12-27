import asyncio
import atexit
import hashlib
import json
import logging
import re
import math
import random
import time
import concurrent.futures
from datetime import datetime, timedelta, timezone
from typing import Optional, List, Dict, Tuple, Any, Callable
from src.config.settings import settings
from src.utils.redis_client import get_redis_client
from src.database import save_llm_metrics, add_model_to_blacklist, get_active_blacklisted_models, remove_model_from_blacklist

logger = logging.getLogger(__name__)


class MarketClosedError(RuntimeError):
    """Raised when an LLM call is attempted while the market is closed.

    Hard fail-closed gate: callers must treat this as 'no LLM available'
    and degrade to non-LLM behaviour (HOLD / skip), never retry.
    """
    pass

# Shared thread pool for chunk summarization to avoid creating/destroying
# a pool on every split/merge operation.
_split_merge_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=5, thread_name_prefix="split-merge"
)
atexit.register(lambda: _split_merge_executor.shutdown(wait=False))

# Dedicated thread pool for LLM calls to prevent exhausting the default asyncio
# executor, which would block the web server and Telegram bot.
_llm_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=20, thread_name_prefix="llm-call"
)
atexit.register(lambda: _llm_executor.shutdown(wait=False))

# Cache for _should_use_primary_model() to avoid repeated timezone/holiday calculations.
_primary_model_cache: Optional[bool] = None
_primary_model_cache_ts: float = 0.0
_primary_model_cache_settings: Optional[tuple] = None
_PRIMARY_MODEL_CACHE_TTL = 30.0


def _invalidate_primary_model_cache():
    """Clear the primary model cache so settings changes take effect immediately."""
    global _primary_model_cache, _primary_model_cache_ts, _primary_model_cache_settings
    _primary_model_cache = None
    _primary_model_cache_ts = 0.0
    _primary_model_cache_settings = None

def estimate_tokens(text: str) -> int:
    """Rough estimate of token count (1 token ~ 4 chars)."""
    return len(text) // 4

def _round_to_n_sf(x: float, n: int = 6) -> float:
    """Round a float to n significant figures."""
    if x == 0 or math.isnan(x) or math.isinf(x):
        return x
    return round(x, n - 1 - int(math.floor(math.log10(abs(x)))))

def _get_max_input_tokens(provider: str, model_type: str, is_fallback: bool) -> int:
    """Return the max input tokens for the given provider, model type, and fallback status."""
    if provider == "openai":
        if is_fallback:
            if model_type == "mind":
                return settings.OPENAI_MIND_FALLBACK_MAX_INPUT_TOKENS
            elif model_type == "weak":
                return settings.OPENAI_WEAK_FALLBACK_MAX_INPUT_TOKENS
            elif model_type == "sentiment":
                return settings.OPENAI_SENTIMENT_FALLBACK_MAX_INPUT_TOKENS
            else:
                return settings.OPENAI_ACTUATOR_FALLBACK_MAX_INPUT_TOKENS
        else:
            if model_type == "mind":
                return settings.OPENAI_MIND_MAX_INPUT_TOKENS
            elif model_type == "weak":
                return settings.OPENAI_WEAK_MAX_INPUT_TOKENS
            elif model_type == "sentiment":
                return settings.OPENAI_SENTIMENT_MAX_INPUT_TOKENS
            else:
                return settings.OPENAI_ACTUATOR_MAX_INPUT_TOKENS
    elif provider == "ollama":
        if is_fallback:
            if model_type == "mind":
                return settings.OLLAMA_MIND_FALLBACK_MAX_INPUT_TOKENS
            elif model_type == "weak":
                return settings.OLLAMA_WEAK_FALLBACK_MAX_INPUT_TOKENS
            elif model_type == "sentiment":
                return settings.OLLAMA_SENTIMENT_FALLBACK_MAX_INPUT_TOKENS
            else:
                return settings.OLLAMA_ACTUATOR_FALLBACK_MAX_INPUT_TOKENS
        else:
            if model_type == "mind":
                return settings.OLLAMA_MIND_MAX_INPUT_TOKENS
            elif model_type == "weak":
                return settings.OLLAMA_WEAK_MAX_INPUT_TOKENS
            elif model_type == "sentiment":
                return settings.OLLAMA_SENTIMENT_MAX_INPUT_TOKENS
            else:
                return settings.OLLAMA_ACTUATOR_MAX_INPUT_TOKENS
    raise ValueError(f"Unsupported LLM provider: {provider}")

def _get_weak_model_config() -> tuple:
    """Return (provider, model, base_url, api_key) for the weak model."""
    provider = settings.LLM_WEAK_PROVIDER or settings.LLM_PROVIDER
    if provider == "openai":
        models = settings.OPENAI_WEAK_MODEL or settings.OPENAI_MODEL
        base_url = settings.OPENAI_WEAK_BASE_URL or settings.OPENAI_BASE_URL
        api_key = settings.OPENAI_WEAK_API_KEY or settings.OPENAI_API_KEY
    elif provider == "ollama":
        models = settings.OLLAMA_WEAK_MODEL or settings.OLLAMA_MODEL
        base_url = settings.OLLAMA_WEAK_BASE_URL or settings.OLLAMA_BASE_URL
        api_key = settings.OLLAMA_WEAK_API_KEY or settings.OLLAMA_API_KEY
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    model = models[0] if models else None
    return (provider, model, base_url, api_key)

def _split_and_merge_prompt(
    prompt: str,
    system_prompt: str,
    model_type: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: Optional[float],
    timeout: float,
    max_input_tokens: int,
    depth: int = 0,
) -> str:
    """
    Splits an oversized prompt into chunks, summarizes each chunk using the weak LLM,
    and merges the summaries into a single prompt that fits within the context window.
    """
    if depth >= 3:
        logger.warning("Max split/merge depth reached. Truncating prompt.")
        return prompt[:max_input_tokens * 4]  # 4 chars per token approx

    # Extract output format instructions from the end of the prompt
    # to preserve them verbatim in the merged result.  Without this,
    # summarization condenses the exact JSON schema into a generic
    # description, and the LLM may return free-form text instead of
    # valid JSON.
    output_format_section = ""
    json_marker_idx = prompt.rfind("Return JSON:")
    if json_marker_idx != -1:
        output_format_section = prompt[json_marker_idx:]
        prompt = prompt[:json_marker_idx].rstrip()

    logger.warning(
        "Prompt size exceeds context window limit (%d tokens). Splitting and merging (depth=%d)...",
        max_input_tokens, depth
    )

    # Use the weak model for summarization to save time and tokens
    weak_provider, weak_model, weak_base_url, weak_api_key = _get_weak_model_config()
    weak_max_tokens = _get_max_input_tokens(weak_provider, "weak", False)

    # The chunk limit must fit within the weak model's context window, leaving room for instructions.
    # Decrease the chunk limit with each recursion depth to ensure the merged prompt shrinks.
    chunk_limit = max(int(weak_max_tokens * 0.6 / (1 + depth * 0.5)), 1000)

    def _split_text(text: str, limit: int) -> List[str]:
        """Recursively split text by paragraphs, lines, and words to fit within limit."""
        if estimate_tokens(text) <= limit:
            return [text]
        
        # Try splitting by double newlines (paragraphs)
        parts = text.split('\n\n')
        if len(parts) > 1:
            return _aggregate_chunks(parts, limit)
        
        # Try splitting by single newlines (lines)
        parts = text.split('\n')
        if len(parts) > 1:
            return _aggregate_chunks(parts, limit)
        
        # Try splitting by words
        words = text.split(' ')
        if len(words) > 1:
            return _aggregate_chunks(words, limit, separator=' ')
        
        # If it's a single huge word, just truncate it
        return [text[:limit * 4]]  # 4 chars per token approx

    def _aggregate_chunks(parts: List[str], limit: int, separator: str = '\n\n') -> List[str]:
        """Aggregate parts into chunks that fit within the limit."""
        chunks = []
        current_chunk = ""
        for part in parts:
            candidate = current_chunk + separator + part if current_chunk else part
            if estimate_tokens(candidate) > limit:
                # Flush the current chunk if it has content
                if current_chunk:
                    chunks.append(current_chunk)
                # If the part itself is too large, split it recursively
                if estimate_tokens(part) > limit:
                    chunks.extend(_split_text(part, limit))
                    current_chunk = ""
                else:
                    current_chunk = part
            else:
                current_chunk = candidate
        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    # Initial split by paragraphs
    paragraphs = prompt.split('\n\n')
    chunks = _aggregate_chunks(paragraphs, chunk_limit)

    def _summarize_chunk(i: int, chunk: str) -> str:
        logger.info("Summarizing chunk %d/%d using weak model...", i + 1, len(chunks))
        summary_prompt = (
            f"You are processing part {i+1} of {len(chunks)} of a large market analysis prompt. "
            f"Summarize the key data points, indicators, and insights from this chunk. "
            f"Preserve all important numbers, dates, and entity names.\n\n"
            f"Chunk:\n{chunk}"
        )
        
        try:
            # Use a fixed low temperature and capped timeout for summarization
            summary_temperature = 0.1
            summary_timeout = min(settings.LLM_TIMEOUT, 60.0)
            
            # Call the LLM to summarize the chunk
            if weak_provider == "openai":
                from src.llm.llm_client import _get_openai_response
                result = _get_openai_response(
                    prompt=summary_prompt,
                    system_prompt="You are an expert summarizer for a stock trading bot.",
                    model=weak_model,
                    base_url=weak_base_url,
                    api_key=weak_api_key,
                    temperature=summary_temperature,
                    timeout=summary_timeout,
                    messages=None,
                    add_cache_control=False,
                    thinking_enabled=False,
                )
            else:
                from src.llm.llm_client import _get_ollama_response
                result = _get_ollama_response(
                    prompt=summary_prompt,
                    system_prompt="You are an expert summarizer for a stock trading bot.",
                    model=weak_model,
                    base_url=weak_base_url,
                    api_key=weak_api_key,
                    temperature=summary_temperature,
                    timeout=summary_timeout,
                    messages=None,
                    add_cache_control=False,
                    thinking_enabled=False,
                )
            return result["content"]
        except Exception as e:
            logger.error("Failed to summarize chunk %d: %s. Truncating instead.", i + 1, e, exc_info=True)
            # If summarization fails, truncate the chunk to fit the weak model's limit
            return chunk[:chunk_limit * 4]

    # Summarize chunks in parallel using the shared module-level thread pool
    future_to_chunk = {
        _split_merge_executor.submit(_summarize_chunk, i, chunk): i
        for i, chunk in enumerate(chunks)
    }
    
    # Enforce a global timeout for the summarization phase to prevent
    # the split/merge loop from hanging indefinitely if all weak model calls hang.
    # Scale the timeout based on the number of chunks to allow sufficient time
    # for large prompts.
    global_summary_timeout = max(
        settings.LLM_SUMMARY_TIMEOUT_MIN,
        len(chunks) * settings.LLM_SUMMARY_TIMEOUT_PER_CHUNK,
    )
    done, not_done = concurrent.futures.wait(
        future_to_chunk, timeout=global_summary_timeout
    )
    
    results = [None] * len(chunks)
    for future in not_done:
        future.cancel()
        idx = future_to_chunk[future]
        logger.warning(
            "Chunk %d summarization timed out after %.1fs. Truncating instead.",
            idx, global_summary_timeout
        )
        results[idx] = chunks[idx][:chunk_limit * 4]
        
    for future in done:
        idx = future_to_chunk[future]
        try:
            results[idx] = future.result()
        except Exception as e:
            logger.error("Chunk %d summarization failed unexpectedly: %s", idx, e, exc_info=True)
            results[idx] = chunks[idx][:chunk_limit * 4]
            
    summaries = [r for r in results if r is not None]
    
    # Combine summaries into a new prompt
    merged_prompt = (
        "The following is a merged summary of a large market analysis prompt. "
        "Use this information to make your trading decision.\n\n"
        + "\n\n".join(summaries)
    )

    # Append the preserved output format section verbatim so the LLM
    # always receives the exact JSON schema instructions.
    if output_format_section:
        merged_prompt = merged_prompt + "\n\n" + output_format_section

    # If the merged prompt is still too large, split and merge again
    if estimate_tokens(merged_prompt) > max_input_tokens:
        logger.warning("Merged prompt still exceeds limit (%d tokens). Splitting again...", estimate_tokens(merged_prompt))
        return _split_and_merge_prompt(
            prompt=merged_prompt,
            system_prompt=system_prompt,
            model_type=model_type,
            provider=provider,
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout,
            max_input_tokens=max_input_tokens,
            depth=depth + 1,
        )
    
    return merged_prompt


def _normalize_text_for_cache(text: str) -> str:
    """Round all decimal numbers in text to 4 decimal places for stable cache keys.

    This normalizes the cache key so that tiny changes in floating-point values
    (e.g., 1.23456789 vs 1.23456788) don't cause cache misses. The actual prompt
    text sent to the LLM is not affected — only the cache key is normalized.
    Rounding to 4 decimal places preserves enough precision for prices and
    indicators while still normalizing floating-point noise.
    """
    if not text:
        return text
    def _round_num(match):
        try:
            val = float(match.group(0))
            if val == 0 or math.isnan(val) or math.isinf(val):
                return match.group(0)
            # Round to 4 decimal places to normalize floating-point noise.
            return f"{round(val, 4)}"
        except (ValueError, OverflowError):
            return match.group(0)
    return re.sub(r'-?\d+(?:\.\d+)?[eE][+-]?\d+|-?\d+\.\d+', _round_num, text)

def _compute_fee_fingerprint() -> str:
    """Compute a short fingerprint of fee-related settings for cache key inclusion.

    When fee parameters change via settings.reload(), this fingerprint changes,
    invalidating cached LLM responses that contain fee break-even calculations.
    """
    raw = (
        f"{settings.STOCK_FEE_PERC}:{settings.STOCK_FEE_MIN}:{settings.STOCK_FEE_FIXED}:"
        f"{settings.TOBIN_TAX_RATE}:{settings.BTP_FEE_PERC}:{settings.BTP_MIN_FEE}:"
        f"{settings.BTP_IS_PRIMARY_ISSUANCE}"
    )
    return hashlib.md5(raw.encode()).hexdigest()[:8]


def _save_metric(metric_data: dict) -> None:
    """Helper to save LLM metrics and log warnings on failure."""
    try:
        save_llm_metrics(metric_data)
    except Exception as metric_err:
        logger.warning("Failed to save LLM metric: %s", metric_err)


# Providers known to the runtime. Used to disambiguate provider-scoped Redis
# keys (`llm:blacklist:{provider}:{model}`) from legacy model-only keys.
_KNOWN_LLM_PROVIDERS = ("ollama", "openai", "synthetic", "litellm")


def _model_tracking_key(kind: str, model: str, provider: Optional[str] = None) -> str:
    """Build a Redis key for blacklist/failure tracking.

    Provider-scoped keys prevent a failure on one provider from blacklisting a
    same-named model on another provider. ``provider=None`` yields the legacy
    model-only key format (read back-compat / fallback).
    """
    if provider:
        return f"llm:{kind}:{provider}:{model}"
    return f"llm:{kind}:{model}"


def _parse_tracking_key(key: str) -> Tuple[Optional[str], str]:
    """Parse `llm:{kind}:{provider}:{model}` and legacy `llm:{kind}:{model}`."""
    body = key.split(":", 2)[2] if key.count(":") >= 2 else key
    for prov in _KNOWN_LLM_PROVIDERS:
        prefix = f"{prov}:"
        if body.startswith(prefix):
            return prov, body[len(prefix):]
    return None, body


def _sync_blacklist_from_db():
    """Load active blacklisted models from DB into Redis on startup."""
    redis_client = get_redis_client()
    try:
        active = get_active_blacklisted_models()
        for item in active:
            model = item["model"]
            provider = item.get("provider") or None
            expires_at = item["expires_at"]
            if isinstance(expires_at, str):
                expires_at = datetime.fromisoformat(expires_at.replace('Z', '+00:00'))
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
            
            remaining_ttl = (expires_at - datetime.now(timezone.utc)).total_seconds()
            if remaining_ttl > 0:
                key = _model_tracking_key("blacklist", model, provider)
                redis_client.setex(key, int(remaining_ttl), "1")
            else:
                remove_model_from_blacklist(model, provider)
    except Exception as e:
        logger.warning(f"Failed to sync blacklist from DB: {e}", exc_info=True)

def _is_model_blacklisted(redis_client, model: str, provider: Optional[str] = None) -> bool:
    """Check if a model is currently blacklisted in Redis.

    Provider-scoped keys are checked first; legacy model-only keys are still
    honoured for back-compat until they expire naturally.

    If the blacklist TTL is close to expiring (within 60 seconds), proactively
    removes the blacklist entry to allow the model to be retried sooner rather
    than waiting for the full TTL to elapse.
    """
    try:
        scoped_key = _model_tracking_key("blacklist", model, provider) if provider else None
        legacy_key = _model_tracking_key("blacklist", model)
        active_key = None
        if scoped_key and redis_client.exists(scoped_key):
            active_key = scoped_key
        elif redis_client.exists(legacy_key):
            active_key = legacy_key
        if active_key is None:
            return False
        # Recovery probe: if TTL is about to expire, remove the blacklist
        # early to allow a retry sooner.
        ttl = redis_client.ttl(active_key)
        if ttl is not None and 0 < ttl <= 60:
            logger.info(
                f"Model {model} blacklist TTL nearly expired ({ttl}s), "
                f"removing blacklist early for retry."
            )
            if active_key == scoped_key:
                redis_client.delete(scoped_key)
                redis_client.delete(_model_tracking_key("fail_count", model, provider))
                redis_client.delete(_model_tracking_key("blacklist_level", model, provider))
                try:
                    remove_model_from_blacklist(model, provider)
                except Exception:
                    pass
            else:
                redis_client.delete(legacy_key)
                redis_client.delete(_model_tracking_key("fail_count", model))
                redis_client.delete(_model_tracking_key("blacklist_level", model))
                try:
                    remove_model_from_blacklist(model)
                except Exception:
                    pass
            return False
        return True
    except Exception:
        return False

def _record_model_success(redis_client, model: str, provider: Optional[str] = None):
    """Reset failure counters for (provider, model) on successful call."""
    try:
        if provider:
            redis_client.delete(_model_tracking_key("fail_count", model, provider))
            redis_client.delete(_model_tracking_key("blacklist_level", model, provider))
            remove_model_from_blacklist(model, provider)
        else:
            redis_client.delete(_model_tracking_key("fail_count", model))
            redis_client.delete(_model_tracking_key("blacklist_level", model))
            remove_model_from_blacklist(model)
    except Exception as e:
        logger.debug(f"Failed to record model success: {type(e).__name__}: {e}")

def _record_model_failure(redis_client, model: str, provider: str, error: str):
    """Track failures per (provider, model) and blacklist if threshold reached."""
    try:
        fail_key = _model_tracking_key("fail_count", model, provider)
        level_key = _model_tracking_key("blacklist_level", model, provider)
        blacklist_key = _model_tracking_key("blacklist", model, provider)
        fail_count = redis_client.incr(fail_key)
        redis_client.expire(fail_key, 3600)  # 1 hour window
        
        if fail_count >= 5:
            level = int(redis_client.get(level_key) or 1)
            ttl = min(1800 * level, 7200)  # 30min * level, max 2h
            redis_client.setex(blacklist_key, ttl, "1")
            redis_client.incr(level_key)
            redis_client.expire(level_key, 86400 * 7)  # keep level for 7 days
            redis_client.delete(fail_key)
            
            expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
            add_model_to_blacklist(model, provider, error[:500], expires_at)
            logger.warning(
                f"Model {model} (provider={provider}) blacklisted for {ttl}s due to repeated failures."
            )
    except Exception as e:
        logger.warning(f"Failed to record model failure: {e}", exc_info=True)


def get_model_failure_stats() -> List[Dict[str, Any]]:
    """Get current failure counts and blacklist levels from Redis."""
    redis_client = get_redis_client()
    stats = {}

    def _scan_keys(pattern: str) -> List[str]:
        """SCAN-based key listing: avoids O(N) redis.keys() blocking scans."""
        out: List[str] = []
        cursor = 0
        try:
            while True:
                cursor, keys = redis_client.scan(cursor=cursor, match=pattern, count=100)
                out.extend(keys)
                if cursor == 0:
                    break
        except Exception as e:
            logger.warning(f"SCAN failed for pattern {pattern}: {e}")
        return out

    def _entry(provider: Optional[str], model: str) -> Dict[str, Any]:
        entry_key = (provider or "", model)
        if entry_key not in stats:
            stats[entry_key] = {
                "provider": provider,
                "model": model,
                "fail_count": 0,
                "blacklist_level": 0,
                "blacklisted": False,
                "ttl_remaining": 0,
            }
        return stats[entry_key]

    try:
        # Get all fail count keys
        fail_keys = _scan_keys("llm:fail_count:*")
        for key in fail_keys:
            if isinstance(key, bytes):
                key = key.decode('utf-8')
            provider, model = _parse_tracking_key(key)
            entry = _entry(provider, model)
            entry["fail_count"] = int(redis_client.get(key) or 0)
        
        # Get all blacklist level keys
        level_keys = _scan_keys("llm:blacklist_level:*")
        for key in level_keys:
            if isinstance(key, bytes):
                key = key.decode('utf-8')
            provider, model = _parse_tracking_key(key)
            entry = _entry(provider, model)
            entry["blacklist_level"] = int(redis_client.get(key) or 1)
        
        # Get all active blacklist keys
        blacklist_keys = _scan_keys("llm:blacklist:*")
        for key in blacklist_keys:
            if isinstance(key, bytes):
                key = key.decode('utf-8')
            provider, model = _parse_tracking_key(key)
            entry = _entry(provider, model)
            entry["blacklisted"] = True
            ttl = redis_client.ttl(key)
            entry["ttl_remaining"] = ttl if ttl > 0 else 0
            
    except Exception as e:
        logger.warning(f"Failed to get model failure stats: {e}", exc_info=True)
    
    return list(stats.values())


def record_llm_circuit_breaker_failure():
    """Increment the consecutive LLM failure counter (circuit breaker accounting).

    Used both when all providers fail internally and by callers whose outer
    asyncio.wait_for timeout cancels the LLM call before it can record its own
    failure — so external timeouts are not silently undercounted.
    """
    try:
        redis_client = get_redis_client()
        redis_client.incr("llm:consecutive_failures")
        redis_client.expire("llm:consecutive_failures", 3600)
    except Exception:
        pass


async def is_llm_circuit_breaker_active(check_primary_model: bool = False) -> bool:
    """Check if the LLM circuit breaker is currently active.

    Returns True if consecutive LLM failures exceed the threshold.
    When check_primary_model is True, only returns True if primary models
    are in use (market open/pre-market). During market closed hours with
    fallback models, returns False to allow fallback model handling.
    """
    redis_client = get_redis_client()
    try:
        fail_count_raw = await asyncio.to_thread(redis_client.get, "llm:consecutive_failures")
        fail_count = int(fail_count_raw) if fail_count_raw else 0
    except Exception:
        return False

    if fail_count < settings.LLM_CIRCUIT_BREAKER_THRESHOLD:
        return False

    if check_primary_model and not _should_use_primary_model():
        return False

    return True


def _build_cache_key(
    messages: Optional[List[Dict[str, str]]],
    system_prompt: str,
    model_type: str,
    provider: str,
    model: str,
    cache_temp: Optional[float],
    market_hash: Optional[str],
    prompt: str,
) -> str:
    """Build the Redis cache key based on prompt/messages and model config."""
    fee_fp = _compute_fee_fingerprint()
    if messages is not None:
        normalized_messages = [
            {**msg, "content": _normalize_text_for_cache(msg.get("content", ""))}
            for msg in messages
        ]
        key_data = json.dumps(
            {"messages": normalized_messages, "system": _normalize_text_for_cache(system_prompt), "model_type": model_type,
             "provider": provider, "model": model,
             "temperature": cache_temp if cache_temp is not None else settings.LLM_TEMPERATURE,
             "cache_version": settings.LLM_CACHE_VERSION,
             "fee_fp": fee_fp},
            sort_keys=True
        )
        return f"llm:{hashlib.sha256(key_data.encode()).hexdigest()}"
    elif market_hash:
        sys_hash = hashlib.sha256(system_prompt.encode()).hexdigest()[:16] if system_prompt else "none"
        return f"llm:{settings.LLM_CACHE_VERSION}:{fee_fp}:{provider}:{model}:{model_type}:market:{market_hash}:sys:{sys_hash}:t{cache_temp if cache_temp is not None else 'def'}"
    else:
        key_data = json.dumps(
            {"prompt": _normalize_text_for_cache(prompt), "system": _normalize_text_for_cache(system_prompt), "model_type": model_type,
             "provider": provider, "model": model,
             "temperature": cache_temp if cache_temp is not None else settings.LLM_TEMPERATURE,
             "cache_version": settings.LLM_CACHE_VERSION,
             "fee_fp": fee_fp},
            sort_keys=True
        )
        return f"llm:{hashlib.sha256(key_data.encode()).hexdigest()}"


def _resolve_cache_key_candidates(
    messages: Optional[List[Dict[str, str]]],
    system_prompt: str,
    model_type: str,
    provider: Optional[str],
    models: List[str],
    cache_temp: Optional[float],
    market_hash: Optional[str],
    prompt: str,
    filter_blacklisted: bool = True,
) -> List[Tuple[str, Optional[str], str]]:
    """Return ``(cache_key, provider, model)`` for each model that can produce a response.

    Responses are stored under the key of the model that actually produced
    them (see ``get_cached_llm_response``), not under ``models[0]``. A cache
    lookup therefore must enumerate the configured pool, carrying each
    candidate's own model so a hit always reports true provenance.
    """
    if not provider or not models:
        return []
    if isinstance(models, str):
        models = [models]
    redis_client = get_redis_client() if filter_blacklisted else None
    candidates: List[Tuple[str, Optional[str], str]] = []
    seen = set()
    for m in models:
        if not m or m in seen:
            continue
        seen.add(m)
        if redis_client is not None and _is_model_blacklisted(redis_client, m, provider):
            continue
        key = _build_cache_key(messages, system_prompt, model_type, provider, m, cache_temp, market_hash, prompt)
        candidates.append((key, provider, m))
    return candidates


def _get_cached_response(
    redis_client,
    cache_key: str,
    model_type: str,
    provider: str,
    model: str,
    request_type: Optional[str],
) -> Optional[dict]:
    """Attempt to fetch a cached LLM response from Redis."""
    try:
        cached = redis_client.get(cache_key)
        if cached:
            try:
                data = json.loads(cached)
                if isinstance(data, dict) and "response" in data:
                    # Never serve an entry whose stored provenance does not match
                    # the (provider, model) namespace of the key we looked up:
                    # a mismatched entry is cross-model cache poisoning.
                    stored_provider = data.get("provider")
                    stored_model = data.get("model")
                    if model is not None and stored_model is not None and stored_model != model:
                        logger.warning(
                            "Ignoring LLM cache entry with mismatched model: key_model=%s stored_model=%s",
                            model, stored_model,
                        )
                        return None
                    if provider is not None and stored_provider is not None and stored_provider != provider:
                        logger.warning(
                            "Ignoring LLM cache entry with mismatched provider: key_provider=%s stored_provider=%s",
                            provider, stored_provider,
                        )
                        return None
                    logger.info("LLM cache hit: key=%.32s, model_type=%s", cache_key, model_type)
                    _save_metric({
                        "timestamp": time.time(),
                        "provider": stored_provider if stored_provider is not None else provider,
                        "model": stored_model if stored_model is not None else model,
                        "model_type": model_type,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "cache_hit": 1,
                        "latency_ms": 0,
                        "error": None,
                        "request_type": request_type,
                        "is_fallback": data.get("is_fallback", False),
                    })
                    return data
            except (json.JSONDecodeError, TypeError):
                pass
    except Exception as e:
        logger.warning(f"Redis cache get failed: {type(e).__name__}: {e}. Proceeding without cache.", exc_info=True)
    return None


def _manage_context_window(
    messages: Optional[List[Dict[str, str]]],
    prompt: str,
    system_prompt: str,
    model_type: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str,
    temperature: Optional[float],
    effective_timeout: float,
    max_input_tokens: int,
    effective_limit: int,
) -> Tuple[Optional[List[Dict[str, str]]], str]:
    """Manage context window limits by splitting and merging oversized prompts."""
    if messages is not None:
        total_tokens = sum(estimate_tokens(msg.get("content", "")) for msg in messages) + estimate_tokens(system_prompt)
        if total_tokens > effective_limit:
            logger.warning(
                "Messages size (~%d tokens) exceeds context window limit (%d). Splitting and merging...",
                total_tokens, effective_limit
            )
            messages = [dict(msg) for msg in messages]
            if messages and messages[-1]["role"] == "user":
                user_content = messages[-1]["content"]
                merged_content = _split_and_merge_prompt(
                    prompt=user_content,
                    system_prompt=system_prompt,
                    model_type=model_type,
                    provider=provider,
                    model=model,
                    base_url=base_url,
                    api_key=api_key,
                    temperature=temperature,
                    timeout=effective_timeout,
                    max_input_tokens=effective_limit - estimate_tokens(system_prompt),
                )
                messages[-1]["content"] = merged_content
    else:
        prompt_tokens = estimate_tokens(prompt) + estimate_tokens(system_prompt)
        if prompt_tokens > effective_limit:
            prompt = _split_and_merge_prompt(
                prompt=prompt,
                system_prompt=system_prompt,
                model_type=model_type,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key=api_key,
                temperature=temperature,
                timeout=effective_timeout,
                max_input_tokens=effective_limit - estimate_tokens(system_prompt),
            )
    return messages, prompt


def _execute_primary_call(
    provider: str,
    models: List[str],
    base_url: str,
    api_key: str,
    temperature: Optional[float],
    effective_timeout: float,
    messages: Optional[List[Dict[str, str]]],
    api_messages: Optional[List[Dict[str, str]]],
    prompt: str,
    system_prompt: str,
    add_cache_control: bool,
    thinking_enabled: bool,
    model_type: str,
    request_type: Optional[str],
    is_fallback: bool,
    reasoning_effort: str = "low",
    max_tokens: Optional[int] = None,
) -> Tuple[str, dict, str, str, bool]:
    """Execute the primary LLM call and return response, usage, and model info."""
    redis_client = get_redis_client()
    available_models = [m for m in models if not _is_model_blacklisted(redis_client, m, provider)]
    
    if not available_models:
        raise RuntimeError("All primary models are blacklisted or unavailable")
        
    shuffled_models = random.sample(available_models, len(available_models))
    last_e = None
    for model in shuffled_models:
        start_time = time.time()
        try:
            model_add_cache_control = (
                add_cache_control
                and _provider_matches_prompt_caching(
                    provider, model, settings.LLM_PROMPT_CACHING_CONTROL_PROVIDERS
                )
            )
            if provider == "openai":
                from src.llm.llm_client import _get_openai_response
                result = _get_openai_response(
                    prompt=prompt if messages is None else "",
                    system_prompt=system_prompt if messages is None else "",
                    model=model, base_url=base_url, api_key=api_key,
                    temperature=temperature, timeout=effective_timeout,
                    messages=api_messages,
                    add_cache_control=model_add_cache_control,
                    thinking_enabled=thinking_enabled,
                    reasoning_effort=reasoning_effort,
                    max_retries=3,
                    max_tokens=max_tokens,
                )
            else:
                from src.llm.llm_client import _get_ollama_response
                result = _get_ollama_response(
                    prompt=prompt if messages is None else "",
                    system_prompt=system_prompt if messages is None else "",
                    model=model, base_url=base_url, api_key=api_key,
                    temperature=temperature, timeout=effective_timeout,
                    messages=api_messages,
                    add_cache_control=model_add_cache_control,
                    thinking_enabled=thinking_enabled,
                    reasoning_effort=reasoning_effort,
                    max_retries=3,
                    max_tokens=max_tokens,
                )

            response_text = result["content"]
            usage = result.get("usage", {})

            if not response_text or not response_text.strip():
                raise RuntimeError("LLM returned an empty response")
            
            _record_model_success(redis_client, model, provider)
            return response_text, usage, provider, model, is_fallback
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            _save_metric({
                "timestamp": time.time(),
                "provider": provider,
                "model": model,
                "model_type": model_type,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_hit": 0,
                "latency_ms": latency_ms,
                "error": str(e)[:500],
                "request_type": request_type,
                "is_fallback": is_fallback,
            })
            logger.error("LLM primary call failed (provider=%s, model=%s, model_type=%s): %s", provider, model, model_type, e, exc_info=True)
            _record_model_failure(redis_client, model, provider, str(e))
            last_e = e
    if last_e:
        raise last_e
    raise RuntimeError("No primary models configured")


def _try_fallback_models(
    provider_name: str,
    fallback_models: List[str],
    fallback_base_url: str,
    fallback_api_key: str,
    model_type: str,
    messages: Optional[List[Dict[str, str]]],
    prompt: str,
    system_prompt: str,
    temperature: Optional[float],
    effective_timeout: float,
    api_messages: Optional[List[Dict[str, str]]],
    add_cache_control: bool,
    thinking_enabled: bool,
    request_type: Optional[str],
    reasoning_effort: str,
    original_error: Exception,
    call_func: Callable,
    max_tokens: Optional[int] = None,
) -> Tuple[str, dict, str, str, bool]:
    """Try a list of fallback models for a given provider."""
    if not fallback_models:
        logger.warning(
            "Fallback provider is %s but no fallback models configured. "
            "Original error: %s", provider_name, original_error
        )
        raise

    if provider_name == "openai" and not (fallback_api_key or fallback_base_url):
        logger.warning(
            "Fallback provider is openai but no API key or base URL configured. "
            "Original error: %s", original_error
        )
        raise
    if provider_name == "ollama" and not fallback_base_url:
        logger.warning(
            "Fallback provider is ollama but no base URL configured. "
            "Original error: %s", original_error
        )
        raise

    # Context window management for fallback (done once)
    fb_max_input_tokens = _get_max_input_tokens(provider_name, model_type, True)
    fb_effective_limit = int(fb_max_input_tokens * 0.8)
    if messages is not None:
        fb_total_tokens = sum(estimate_tokens(msg.get("content", "")) for msg in messages) + estimate_tokens(system_prompt)
        if fb_total_tokens > fb_effective_limit:
            logger.warning("Fallback messages size (~%d tokens) exceeds limit (%d). Splitting...", fb_total_tokens, fb_effective_limit)
            messages = [dict(msg) for msg in messages]
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] = _split_and_merge_prompt(
                    prompt=messages[-1]["content"],
                    system_prompt=system_prompt,
                    model_type=model_type,
                    provider=provider_name,
                    model=fallback_models[0],
                    base_url=fallback_base_url,
                    api_key=fallback_api_key,
                    temperature=temperature,
                    timeout=effective_timeout,
                    max_input_tokens=fb_effective_limit - estimate_tokens(system_prompt),
                )
                api_messages = []
                if system_prompt:
                    api_messages.append({"role": "system", "content": system_prompt})
                api_messages.extend(messages)
    else:
        fb_prompt_tokens = estimate_tokens(prompt) + estimate_tokens(system_prompt)
        if fb_prompt_tokens > fb_effective_limit:
            prompt = _split_and_merge_prompt(
                prompt=prompt,
                system_prompt=system_prompt,
                model_type=model_type,
                provider=provider_name,
                model=fallback_models[0],
                base_url=fallback_base_url,
                api_key=fallback_api_key,
                temperature=temperature,
                timeout=effective_timeout,
                max_input_tokens=fb_effective_limit - estimate_tokens(system_prompt),
            )

    redis_client = get_redis_client()
    available_fallback_models = [m for m in fallback_models if not _is_model_blacklisted(redis_client, m, provider_name)]
    
    if not available_fallback_models:
        logger.warning("All fallback models are blacklisted or unavailable.")
        raise RuntimeError("All fallback models are blacklisted") from original_error
        
    shuffled_fallback_models = random.sample(available_fallback_models, len(available_fallback_models))
    last_fallback_e = None
    for fallback_model in shuffled_fallback_models:
        logger.warning(
            "Primary LLM call failed (%s). Falling back to %s provider "
            "for %s role (model=%s).", original_error, provider_name, model_type, fallback_model
        )
        fallback_start = time.time()
        fallback_model_add_cache_control = (
            add_cache_control
            and _provider_matches_prompt_caching(
                provider_name, fallback_model, settings.LLM_PROMPT_CACHING_CONTROL_PROVIDERS
            )
        )
        try:
            result = call_func(
                prompt=prompt if messages is None else "",
                system_prompt=system_prompt if messages is None else "",
                model=fallback_model,
                base_url=fallback_base_url,
                api_key=fallback_api_key,
                temperature=temperature,
                timeout=settings.LLM_FALLBACK_TIMEOUT,
                messages=api_messages,
                add_cache_control=fallback_model_add_cache_control,
                thinking_enabled=thinking_enabled,
                reasoning_effort=reasoning_effort,
                max_retries=3,
                max_tokens=max_tokens,
            )
            response_text = result["content"]
            usage = result.get("usage", {})
            _record_model_success(redis_client, fallback_model, provider_name)
            return response_text, usage, provider_name, fallback_model, True
        except Exception as fallback_e:
            fallback_latency = (time.time() - fallback_start) * 1000
            _save_metric({
                "timestamp": time.time(),
                "provider": provider_name,
                "model": fallback_model,
                "model_type": model_type,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_hit": 0,
                "latency_ms": fallback_latency,
                "error": str(fallback_e)[:500],
                "request_type": request_type,
                "is_fallback": True,
            })
            logger.error("%s fallback model %s failed: %s", provider_name.capitalize(), fallback_model, fallback_e, exc_info=True)
            _record_model_failure(redis_client, fallback_model, provider_name, str(fallback_e))
            last_fallback_e = fallback_e
    if last_fallback_e:
        raise last_fallback_e
    raise


def _execute_fallback_call(
    e: Exception,
    model_type: str,
    messages: Optional[List[Dict[str, str]]],
    prompt: str,
    system_prompt: str,
    temperature: Optional[float],
    effective_timeout: float,
    api_messages: Optional[List[Dict[str, str]]],
    add_cache_control: bool,
    thinking_enabled: bool,
    request_type: Optional[str],
    provider: str = None,
    reasoning_effort: str = "low",
    max_tokens: Optional[int] = None,
) -> Tuple[str, dict, str, str, bool]:
    """Execute fallback LLM call if primary fails."""
    if not settings.LLM_FALLBACK_ENABLED:
        logger.warning(
            "LLM primary call failed and fallback is disabled (LLM_FALLBACK_ENABLED=False). "
            "Original error: %s", e
        )
        raise

    if model_type == "mind":
        fallback_provider = settings.LLM_MIND_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    elif model_type == "weak":
        fallback_provider = settings.LLM_WEAK_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    elif model_type == "sentiment":
        fallback_provider = settings.LLM_SENTIMENT_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    else:
        fallback_provider = settings.LLM_ACTUATOR_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider

    if not fallback_provider:
        logger.warning(
            "LLM primary call failed and no fallback provider configured. "
            "Original error: %s", e
        )
        raise

    # Re-evaluate cache control for the fallback provider (the per-model check
    # happens in _try_fallback_models once the actual fallback model is chosen).
    fallback_add_cache_control = (
        settings.LLM_PROMPT_CACHING_ENABLED
        and messages is not None
    )

    if fallback_provider == "openai":
        if model_type == "mind":
            fallback_models = settings.OPENAI_MIND_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fallback_base_url = settings.OPENAI_MIND_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fallback_api_key = settings.OPENAI_MIND_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "weak":
            fallback_models = settings.OPENAI_WEAK_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fallback_base_url = settings.OPENAI_WEAK_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fallback_api_key = settings.OPENAI_WEAK_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "sentiment":
            fallback_models = settings.OPENAI_SENTIMENT_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fallback_base_url = settings.OPENAI_SENTIMENT_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fallback_api_key = settings.OPENAI_SENTIMENT_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        else:
            fallback_models = settings.OPENAI_ACTUATOR_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fallback_base_url = settings.OPENAI_ACTUATOR_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fallback_api_key = settings.OPENAI_ACTUATOR_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY

        from src.llm.llm_client import _get_openai_response
        return _try_fallback_models(
            "openai", fallback_models, fallback_base_url, fallback_api_key,
            model_type, messages, prompt, system_prompt, temperature, effective_timeout,
            api_messages, fallback_add_cache_control, thinking_enabled, request_type,
            reasoning_effort, e, _get_openai_response, max_tokens=max_tokens
        )
    elif fallback_provider == "ollama":
        if model_type == "mind":
            fallback_models = settings.OLLAMA_MIND_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fallback_base_url = settings.OLLAMA_MIND_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fallback_api_key = settings.OLLAMA_MIND_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "weak":
            fallback_models = settings.OLLAMA_WEAK_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fallback_base_url = settings.OLLAMA_WEAK_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fallback_api_key = settings.OLLAMA_WEAK_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "sentiment":
            fallback_models = settings.OLLAMA_SENTIMENT_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fallback_base_url = settings.OLLAMA_SENTIMENT_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fallback_api_key = settings.OLLAMA_SENTIMENT_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        else:
            fallback_models = settings.OLLAMA_ACTUATOR_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fallback_base_url = settings.OLLAMA_ACTUATOR_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fallback_api_key = settings.OLLAMA_ACTUATOR_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY

        from src.llm.llm_client import _get_ollama_response
        return _try_fallback_models(
            "ollama", fallback_models, fallback_base_url, fallback_api_key,
            model_type, messages, prompt, system_prompt, temperature, effective_timeout,
            api_messages, fallback_add_cache_control, thinking_enabled, request_type,
            reasoning_effort, e, _get_ollama_response, max_tokens=max_tokens
        )
    else:
        raise


def _try_aol_model(
    model_type: str,
    messages: Optional[List[Dict[str, str]]],
    prompt: str,
    system_prompt: str,
    temperature: Optional[float],
    effective_timeout: float,
    add_cache_control: bool,
    thinking_enabled: bool,
    request_type: Optional[str] = None,
    reasoning_effort: str = "low",
    max_tokens: Optional[int] = None,
) -> Optional[Tuple[str, dict, str, str]]:
    """Try the AOL (Always Online) models. Returns (response_text, usage, provider, model) or None on failure."""
    aol_provider = settings.AOL_LLM_PROVIDER
    aol_models = settings.AOL_LLM_MODEL
    aol_base_url = settings.AOL_BASE_URL
    aol_api_key = settings.AOL_LLM_API_KEY

    if not aol_provider or not aol_models:
        return None

    # Use a dedicated timeout for AOL calls instead of the caller's effective_timeout
    effective_timeout = settings.AOL_TIMEOUT

    # Context window management for AOL model
    aol_max_input_tokens = settings.AOL_MAX_INPUT_TOKENS
    aol_effective_limit = int(aol_max_input_tokens * 0.8)
    if messages is not None:
        aol_total_tokens = sum(estimate_tokens(msg.get("content", "")) for msg in messages) + estimate_tokens(system_prompt)
        if aol_total_tokens > aol_effective_limit:
            logger.warning("AOL messages size (~%d tokens) exceeds limit (%d). Splitting...", aol_total_tokens, aol_effective_limit)
            messages = [dict(msg) for msg in messages]
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"] = _split_and_merge_prompt(
                    prompt=messages[-1]["content"],
                    system_prompt=system_prompt,
                    model_type=model_type,
                    provider=aol_provider,
                    model=aol_models[0],
                    base_url=aol_base_url,
                    api_key=aol_api_key,
                    temperature=temperature,
                    timeout=effective_timeout,
                    max_input_tokens=aol_effective_limit - estimate_tokens(system_prompt),
                )
    else:
        aol_prompt_tokens = estimate_tokens(prompt) + estimate_tokens(system_prompt)
        if aol_prompt_tokens > aol_effective_limit:
            prompt = _split_and_merge_prompt(
                prompt=prompt,
                system_prompt=system_prompt,
                model_type=model_type,
                provider=aol_provider,
                model=aol_models[0],
                base_url=aol_base_url,
                api_key=aol_api_key,
                temperature=temperature,
                timeout=effective_timeout,
                max_input_tokens=aol_effective_limit - estimate_tokens(system_prompt),
            )

    redis_client = get_redis_client()
    available_models = [m for m in aol_models if not _is_model_blacklisted(redis_client, m, aol_provider)]
    if not available_models:
        logger.warning("All AOL models are blacklisted. Bypassing blacklist for last-resort fallback.")
        available_models = aol_models

    shuffled_models = random.sample(available_models, len(available_models))
    for aol_model in shuffled_models:
        logger.info("Trying AOL (Always Online) model %s (provider=%s).", aol_model, aol_provider)
        try:
            aol_api_messages = None
            if messages is not None:
                aol_api_messages = []
                if system_prompt:
                    aol_api_messages.append({"role": "system", "content": system_prompt})
                aol_api_messages.extend(messages)

            aol_add_cache_control = (
                add_cache_control
                and _provider_matches_prompt_caching(
                    aol_provider, aol_model, settings.LLM_PROMPT_CACHING_CONTROL_PROVIDERS
                )
            )

            if aol_provider == "openai":
                from src.llm.llm_client import _get_openai_response
                result = _get_openai_response(
                    prompt=prompt if messages is None else "",
                    system_prompt=system_prompt if messages is None else "",
                    model=aol_model, base_url=aol_base_url, api_key=aol_api_key,
                    temperature=temperature, timeout=effective_timeout,
                    messages=aol_api_messages,
                    add_cache_control=aol_add_cache_control,
                    thinking_enabled=thinking_enabled,
                    reasoning_effort=reasoning_effort,
                    max_retries=3,
                    max_tokens=max_tokens,
                )
            else:
                from src.llm.llm_client import _get_ollama_response
                result = _get_ollama_response(
                    prompt=prompt if messages is None else "",
                    system_prompt=system_prompt if messages is None else "",
                    model=aol_model, base_url=aol_base_url, api_key=aol_api_key,
                    temperature=temperature, timeout=effective_timeout,
                    messages=aol_api_messages,
                    add_cache_control=aol_add_cache_control,
                    thinking_enabled=thinking_enabled,
                    reasoning_effort=reasoning_effort,
                    max_retries=3,
                    max_tokens=max_tokens,
                )
            response_text = result["content"]
            usage = result.get("usage", {})
            _record_model_success(redis_client, aol_model, aol_provider)
            return response_text, usage, aol_provider, aol_model
        except Exception as aol_e:
            logger.warning("AOL model %s failed: %s", aol_model, aol_e, exc_info=True)
            _record_model_failure(redis_client, aol_model, aol_provider, str(aol_e))
            _save_metric({
                "timestamp": time.time(),
                "provider": aol_provider,
                "model": aol_model,
                "model_type": model_type,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cache_hit": 0,
                "latency_ms": 0,
                "error": str(aol_e)[:500],
                "request_type": request_type,
                "is_fallback": True,
            })
    return None


def _get_primary_provider_config(model_type: str) -> Tuple[str, List[str], str, str]:
    """Return (provider, models, base_url, api_key) for the primary choice."""
    if model_type == "mind":
        provider = settings.LLM_MIND_PROVIDER or settings.LLM_PROVIDER
    elif model_type == "weak":
        provider = settings.LLM_WEAK_PROVIDER or settings.LLM_PROVIDER
    elif model_type == "sentiment":
        provider = settings.LLM_SENTIMENT_PROVIDER or settings.LLM_PROVIDER
    else:
        provider = settings.LLM_ACTUATOR_PROVIDER or settings.LLM_PROVIDER

    if provider == "openai":
        if model_type == "mind":
            models = settings.OPENAI_MIND_MODEL or settings.OPENAI_MODEL
            base_url = settings.OPENAI_MIND_BASE_URL or settings.OPENAI_BASE_URL
            api_key = settings.OPENAI_MIND_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "weak":
            models = settings.OPENAI_WEAK_MODEL or settings.OPENAI_MODEL
            base_url = settings.OPENAI_WEAK_BASE_URL or settings.OPENAI_BASE_URL
            api_key = settings.OPENAI_WEAK_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "sentiment":
            models = settings.OPENAI_SENTIMENT_MODEL or settings.OPENAI_MODEL
            base_url = settings.OPENAI_SENTIMENT_BASE_URL or settings.OPENAI_BASE_URL
            api_key = settings.OPENAI_SENTIMENT_API_KEY or settings.OPENAI_API_KEY
        else:
            models = settings.OPENAI_ACTUATOR_MODEL or settings.OPENAI_MODEL
            base_url = settings.OPENAI_ACTUATOR_BASE_URL or settings.OPENAI_BASE_URL
            api_key = settings.OPENAI_ACTUATOR_API_KEY or settings.OPENAI_API_KEY
    elif provider == "ollama":
        if model_type == "mind":
            models = settings.OLLAMA_MIND_MODEL or settings.OLLAMA_MODEL
            base_url = settings.OLLAMA_MIND_BASE_URL or settings.OLLAMA_BASE_URL
            api_key = settings.OLLAMA_MIND_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "weak":
            models = settings.OLLAMA_WEAK_MODEL or settings.OLLAMA_MODEL
            base_url = settings.OLLAMA_WEAK_BASE_URL or settings.OLLAMA_BASE_URL
            api_key = settings.OLLAMA_WEAK_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "sentiment":
            models = settings.OLLAMA_SENTIMENT_MODEL or settings.OLLAMA_MODEL
            base_url = settings.OLLAMA_SENTIMENT_BASE_URL or settings.OLLAMA_BASE_URL
            api_key = settings.OLLAMA_SENTIMENT_API_KEY or settings.OLLAMA_API_KEY
        else:
            models = settings.OLLAMA_ACTUATOR_MODEL or settings.OLLAMA_MODEL
            base_url = settings.OLLAMA_ACTUATOR_BASE_URL or settings.OLLAMA_BASE_URL
            api_key = settings.OLLAMA_ACTUATOR_API_KEY or settings.OLLAMA_API_KEY
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    return provider, models, base_url, api_key


def _provider_matches_prompt_caching(
    provider: Optional[str],
    model: Optional[str],
    configured: Optional[List[str]],
) -> bool:
    """Return True when provider or model prefix matches a caching-provider entry.

    Entries may be TradeLedger provider names (e.g. "openai") or model-family
    prefixes for OpenAI-compatible routers (e.g. "openrouter" matches
    "openrouter/free"). Trailing "/" or "*" wildcards are accepted.
    """
    provider_norm = (provider or "").strip().lower()
    model_norm = (model or "").strip().lower()
    for raw_entry in configured or []:
        entry = str(raw_entry).strip().lower().rstrip("/*")
        if not entry:
            continue
        if provider_norm == entry:
            return True
        if model_norm and (
            model_norm == entry
            or model_norm.startswith(entry + "/")
            or model_norm.startswith(entry + ":")
        ):
            return True
    return False


def _get_effective_temperature(model_type: str, temperature: Optional[float]) -> float:
    """Resolve effective temperature based on model_type and settings."""
    if temperature is not None:
        return temperature
    if model_type == "mind" and settings.LLM_MIND_TEMPERATURE:
        temp_range = settings.parse_temperature_range(settings.LLM_MIND_TEMPERATURE)
        return temp_range[0] if temp_range else settings.LLM_TEMPERATURE
    elif model_type == "weak" and settings.LLM_WEAK_TEMPERATURE:
        temp_range = settings.parse_temperature_range(settings.LLM_WEAK_TEMPERATURE)
        return temp_range[0] if temp_range else settings.LLM_TEMPERATURE
    elif model_type == "actuator" and settings.LLM_ACTUATOR_TEMPERATURE:
        temp_range = settings.parse_temperature_range(settings.LLM_ACTUATOR_TEMPERATURE)
        return temp_range[0] if temp_range else settings.LLM_TEMPERATURE
    else:
        return settings.LLM_TEMPERATURE


def _build_closed_market_candidate_keys(
    messages: Optional[List[Dict[str, str]]],
    system_prompt: str,
    model_type: str,
    gate_temp: Optional[float],
    market_hash: Optional[str],
    prompt: str,
) -> List[Tuple[str, Optional[str], str]]:
    """Build candidate cache keys for the fail-closed market-closed gate.

    Mirrors every key the store path can write: primary provider/models for the
    role (including the sentiment -> weak fallback), role fallback models when
    ``LLM_FALLBACK_ENABLED``, and AOL last-resort models. Used to serve
    entries cached during market hours without issuing any LLM call.
    """
    candidates: List[Tuple[str, Optional[str], str]] = []
    seen = set()

    def _add(prov: Optional[str], models, key_model_type: str) -> None:
        for key, cand_provider, cand_model in _resolve_cache_key_candidates(
            messages, system_prompt, key_model_type, prov, models, gate_temp, market_hash, prompt,
            filter_blacklisted=False,
        ):
            if key not in seen:
                seen.add(key)
                candidates.append((key, cand_provider, cand_model))

    key_model_type = model_type
    try:
        provider, models = _get_primary_provider_config(key_model_type)[:2]
    except Exception as e:
        logger.debug("Market-closed gate: primary provider config unavailable (%s)", e)
        provider, models = None, []
    if not models and key_model_type == "sentiment":
        # Mirror the store path: sentiment without models falls back to weak.
        key_model_type = "weak"
        try:
            provider, models = _get_primary_provider_config(key_model_type)[:2]
        except Exception as e:
            logger.debug("Market-closed gate: weak provider config unavailable for sentiment (%s)", e)
            provider, models = None, []
    _add(provider, models, key_model_type)

    if settings.LLM_FALLBACK_ENABLED:
        try:
            fb_provider, fb_models = _get_fallback_config(key_model_type, provider)[:2]
        except Exception as e:
            logger.debug("Market-closed gate: fallback provider config unavailable (%s)", e)
            fb_provider, fb_models = None, []
        _add(fb_provider, fb_models, key_model_type)

    try:
        _add(settings.AOL_LLM_PROVIDER, settings.AOL_LLM_MODEL, key_model_type)
    except Exception as e:
        logger.debug("Market-closed gate: AOL provider config unavailable (%s)", e)

    return candidates


def get_cached_llm_response(
    prompt: str,
    system_prompt: str = "",
    ttl: Optional[int] = None,
    market_hash: str = None,
    model_type: str = "actuator",
    temperature: Optional[float] = None,
    symbol: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    request_type: Optional[str] = None,
    force_primary_model: bool = False,
    reasoning_effort: str = "low",
) -> Optional[dict]:
    """
    Get an LLM response, using Redis cache to avoid duplicate calls.
    Returns a dict with keys: "response" (str), "provider" (str), "model" (str).
    If market_hash is provided, the cache key is based on that hash
    (representing the market snapshot). Otherwise, the key is based on
    the prompt and system prompt.
    ttl: time-to-live in seconds (default 30 minutes).
    model_type: "mind" for complex reasoning, "actuator" for fast time‑critical decisions.

    When the primary provider call fails, automatically falls back to the
    configured fallback provider (if any) using the per-role fallback settings
    (e.g., LLM_MIND_FALLBACK_PROVIDER, OPENAI_MIND_FALLBACK_MODEL, etc.).
    If no fallback provider is configured for the role, the global
    LLM_FALLBACK_PROVIDER is used. If no fallback is configured at all,
    the original error is re-raised.
    """
    redis_client = get_redis_client()

    # --- Fail-closed market gate (user preference) ---
    # When the market is closed (outside pre-market/open), NO LLM calls at all:
    # serve from cache only, otherwise raise a MarketClosedError.
    # force_primary_model bypasses ONLY the fallback-model downgrade, never
    # this gate — even user-forced re-evaluation must not call the LLM when
    # the market is closed.
    if not is_market_session_active():
        # Serve from cache only when the market is closed. Build candidate cache
        # keys for every model that could have produced a cached response
        # (primary pool, fallback pool when enabled, AOL last resort) so
        # responses cached during market hours still hit; otherwise raise
        # MarketClosedError (no provider call).
        gate_temp = round(_get_effective_temperature(model_type, temperature), 2)
        candidates = _build_closed_market_candidate_keys(
            messages, system_prompt, model_type, gate_temp, market_hash, prompt
        )
        for k, cand_provider, cand_model in candidates:
            try:
                cached_gate = _get_cached_response(redis_client, k, model_type, cand_provider, cand_model, request_type)
            except Exception:
                cached_gate = None
            if cached_gate:
                logger.debug("Market closed: serving cached LLM response (no provider call). model_type=%s", model_type)
                return cached_gate
        raise MarketClosedError(
            f"Market is closed: LLM calls are disabled (model_type={model_type}, request_type={request_type or 'n/a'})."
        )

    if ttl is None:
        if model_type == "mind":
            ttl = settings.LLM_MIND_CACHE_TTL
        elif model_type == "sentiment":
            ttl = settings.LLM_SENTIMENT_CACHE_TTL
        else:
            ttl = settings.LLM_CACHE_TTL


    # Determine effective provider and model for the primary choice
    provider, models, base_url, api_key = _get_primary_provider_config(model_type)

    if not models and model_type == "sentiment":
        logger.warning("No LLM models configured for model_type=sentiment. Falling back to weak model.")
        model_type = "weak"
        provider, models, base_url, api_key = _get_primary_provider_config(model_type)

    if not models:
        logger.error("No LLM models configured for provider=%s, model_type=%s", provider, model_type)
        raise RuntimeError(f"No LLM models configured for provider={provider}, model_type={model_type}")

    # Resolve effective temperature: use explicit temperature if provided,
    # otherwise fall back to per-role temperature, then global temperature.
    temperature = _get_effective_temperature(model_type, temperature)

    max_tokens = settings.LLM_SENTIMENT_MAX_TOKENS if model_type == "sentiment" else None

    # Round temperature to 2 decimal places for cache key to prevent incorrect cache hits
    # while still normalizing minor floating-point noise.
    cache_temp = round(temperature, 2) if temperature is not None else None

    # Determine thinking mode based on model_type
    if model_type == "mind":
        thinking_enabled = settings.LLM_MIND_THINKING_ENABLED
    elif model_type == "weak":
        thinking_enabled = settings.LLM_WEAK_THINKING_ENABLED
    elif model_type == "sentiment":
        thinking_enabled = settings.LLM_SENTIMENT_THINKING_ENABLED
    else:
        thinking_enabled = settings.LLM_ACTUATOR_THINKING_ENABLED

    # Determine effective timeout: use shorter timeout for actuator calls
    if model_type == "actuator":
        effective_timeout = settings.LLM_ACTUATOR_TIMEOUT
    else:
        effective_timeout = settings.LLM_TIMEOUT

    # Prompt caching is evaluated per executed model below; this flag only
    # enables the per-model cache_control check for message-list calls.
    add_cache_control = (
        settings.LLM_PROMPT_CACHING_ENABLED
        and messages is not None
    )

    # When market is closed (not in pre-market), use fallback models only to save tokens.
    # This behavior is only active if LLM_FALLBACK_ENABLED is True.
    is_fallback = False
    if not force_primary_model and not _should_use_primary_model() and settings.LLM_FALLBACK_ENABLED:
        fb_provider, fb_model, fb_base_url, fb_api_key = _get_fallback_provider_config(model_type, provider)
        if fb_provider and fb_model:
            is_fallback = True
            logger.info("Market is closed - using fallback model only (provider=%s, model=%s, model_type=%s)", fb_provider, fb_model, model_type)
            provider = fb_provider
            models = [fb_model]
            base_url = fb_base_url
            api_key = fb_api_key
        else:
            logger.warning("Market is closed but no fallback model is configured for model_type=%s. Using primary model to avoid downtime.", model_type)

    # Look up entries only in the namespaces of models that can actually
    # execute for this request (not blindly under models[0]), so a response
    # produced by one model is never served as another model's answer.
    cache_candidates = _resolve_cache_key_candidates(
        messages, system_prompt, model_type, provider, models, cache_temp, market_hash, prompt
    )
    for candidate_key, candidate_provider, candidate_model in cache_candidates:
        cached_data = _get_cached_response(
            redis_client, candidate_key, model_type, candidate_provider, candidate_model, request_type
        )
        if cached_data:
            return cached_data

    logger.debug("LLM cache miss: model_type=%s, system_prompt=%.200s..., prompt=%.500s...", model_type, system_prompt, prompt)

    # Snapshot the caller's prompt inputs: context-window management may
    # replace `messages`/`prompt`, but the cache key must always derive from
    # the original request so repeat calls hit the stored entry.
    key_messages = messages
    key_prompt = prompt
    primary_model_hint = models[0] if models else "unknown"

    max_input_tokens = _get_max_input_tokens(provider, model_type, is_fallback)
    effective_limit = int(max_input_tokens * 0.8)

    messages, prompt = _manage_context_window(
        messages, prompt, system_prompt, model_type, provider, primary_model_hint, base_url, api_key, temperature, effective_timeout, max_input_tokens, effective_limit
    )

    if messages is not None:
        api_messages = []
        if system_prompt:
            api_messages.append({"role": "system", "content": system_prompt})
        # Use the provided message dicts directly (they already have role/content)
        api_messages.extend(messages)
    else:
        api_messages = None  # will be built inside _get_*_response from prompt/system_prompt

    start_time = time.time()
    try:
        response_text, usage, used_provider, used_model, is_fallback = _execute_primary_call(
            provider, models, base_url, api_key, temperature, effective_timeout, messages, api_messages, prompt, system_prompt, add_cache_control, thinking_enabled, model_type, request_type, is_fallback,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
        )
    except Exception as e:
        try:
            response_text, usage, used_provider, used_model, is_fallback = _execute_fallback_call(
                e, model_type, messages, prompt, system_prompt, temperature, effective_timeout, api_messages, add_cache_control, thinking_enabled, request_type, provider,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
        except Exception as fallback_e:
            aol_result = _try_aol_model(
                model_type, messages, prompt, system_prompt,
                temperature, effective_timeout, add_cache_control, thinking_enabled, request_type,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
            if aol_result is not None:
                response_text = aol_result[0]
                usage = aol_result[1]
                used_provider = aol_result[2]
                used_model = aol_result[3]
                is_fallback = True
            else:
                # All LLM providers failed — increment consecutive failure counter
                record_llm_circuit_breaker_failure()
                logger.exception(f"All LLM providers failed for model_type={model_type}: {fallback_e}")
                raise fallback_e
    if response_text is None:
        logger.warning("LLM returned None response; not caching.")
        _save_metric({
            "timestamp": time.time(),
            "provider": used_provider,
            "model": used_model,
            "model_type": model_type,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "cache_hit": 0,
            "latency_ms": (time.time() - start_time) * 1000,
            "error": "LLM returned None response",
            "request_type": request_type,
            "is_fallback": is_fallback,
        })
        return None

    # Reset consecutive LLM failure counter on success
    try:
        redis_client.delete("llm:consecutive_failures")
    except Exception:
        pass

    latency_ms = (time.time() - start_time) * 1000
    _save_metric({
        "timestamp": time.time(),
        "provider": used_provider,
        "model": used_model,
        "model_type": model_type,
        "prompt_tokens": usage.get("prompt_tokens", 0) if usage else 0,
        "completion_tokens": usage.get("completion_tokens", 0) if usage else 0,
        "total_tokens": usage.get("total_tokens", 0) if usage else 0,
        "cache_hit": 0,
        "latency_ms": latency_ms,
        "error": None,
        "request_type": request_type,
        "is_fallback": is_fallback,
    })

    logger.debug("LLM response cached: %.500s...", response_text)
    cache_data = json.dumps({
        "response": response_text,
        "provider": used_provider,
        "model": used_model,
        "is_fallback": is_fallback,
    })
    # Key the entry by the (provider, model) that actually produced it —
    # including fallback and AOL results — never by the pre-call models[0].
    store_cache_key = _build_cache_key(
        key_messages, system_prompt, model_type, used_provider, used_model, cache_temp, market_hash, key_prompt
    )
    try:
        redis_client.set(store_cache_key, cache_data, ex=ttl)
        logger.debug("LLM cache miss – stored response for key %s (provider=%s, model=%s)", store_cache_key[:32], used_provider, used_model)
    except Exception as e:
        logger.warning(f"Redis cache setex failed: {type(e).__name__}: {e}. Response will not be cached.", exc_info=True)
    return {
        "response": response_text,
        "provider": used_provider,
        "model": used_model,
        "is_fallback": is_fallback,
    }


def _stringify_keys(obj):
    """Recursively convert all dict keys to strings for JSON-safe sorting."""
    if isinstance(obj, dict):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_keys(item) for item in obj]
    return obj


_VOLATILE_KEY_FRAGMENTS = ("timestamp", "fetched_at", "created_at",
                            "published_at", "last_eval", "last_auto_resume",
                            "_last_state_save", "datetime", "last_update", "source")

def _strip_timestamps_from_candle_list(data):
    """Remove timestamps from OHLCV data, handling dicts of timeframes."""
    if isinstance(data, dict):
        # Handle dict of timeframes, e.g., {"1d": [[ts, o, h, l, c, v], ...]}
        return {k: _strip_timestamps_from_candle_list(v) for k, v in data.items()}
    if not isinstance(data, list):
        return data

    # Check if it's a list of candles (list of lists) or a list of dicts
    if data and isinstance(data[0], (list, tuple, dict)):
        result = []
        for candle in data:
            if isinstance(candle, (list, tuple)):
                # Assume first element is timestamp; keep the rest
                result.append(list(candle[1:]))
            elif isinstance(candle, dict):
                result.append({k: v for k, v in candle.items() if "time" not in str(k).lower()})
            else:
                result.append(candle)
        return result
    return data

_strip_ohlcv_timestamps = _strip_timestamps_from_candle_list


def _normalize_and_strip_for_hash(obj, depth=0):
    """Recursively normalize data for stable hashing in a single pass.
    
    Combines _strip_ohlcv_timestamps and _normalize_for_hash:
    - Strips timestamps from OHLCV candle lists.
    - Rounds floats to 6 significant figures.
    - Excludes volatile keys (timestamp, fetched_at, etc.).
    - Converts None to "null" and stringifies dict keys.
    """
    if depth > 10:
        return None
    if isinstance(obj, dict):
        result = {}
        for k, v in obj.items():
            key_str = str(k).lower()
            # Skip volatile keys
            if any(frag in key_str for frag in _VOLATILE_KEY_FRAGMENTS):
                continue
            if key_str == "time" or key_str.endswith("_time") or key_str.startswith("time_"):
                continue
            # Strip timestamps from OHLCV candle lists
            if any(frag in key_str for frag in ("ohlcv_data", "raw_candles", "candles")):
                result[str(k)] = _strip_timestamps_from_candle_list(v)
            else:
                result[str(k)] = _normalize_and_strip_for_hash(v, depth + 1)
        return result
    if isinstance(obj, list):
        return [_normalize_and_strip_for_hash(item, depth + 1) for item in obj]
    if isinstance(obj, float):
        if obj == 0:
            return 0.0
        if math.isnan(obj) or math.isinf(obj):
            return obj
        return _round_to_n_sf(obj, 6)
    if obj is None:
        return "null"
    return obj

_normalize_for_hash = _normalize_and_strip_for_hash


def compute_market_hash(data: dict) -> str:
    """Return a SHA-256 hex digest of the JSON-serialised market data.
    
    Volatile fields (timestamps, etc.) are excluded and floats are rounded
    so that essentially-identical market states produce the same hash,
    enabling LLM response caching.
    """
    normalized = _normalize_and_strip_for_hash(data)
    serialized = json.dumps(normalized, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


def _is_italian_holiday(dt: datetime) -> bool:
    """Check if a given date is an Italian national holiday.

    Uses fixed-date holidays and computes Easter Monday dynamically.
    """
    fixed_holidays = {
        (1, 1),   # New Year's Day
        (1, 6),   # Epiphany
        (4, 25),  # Liberation Day
        (5, 1),   # Labour Day
        (6, 2),   # Republic Day
        (8, 15),  # Assumption of Mary
        (11, 1),  # All Saints' Day
        (12, 8),  # Immaculate Conception
        (12, 25), # Christmas
        (12, 26), # St. Stephen's Day
    }

    if (dt.month, dt.day) in fixed_holidays:
        return True

    # Easter Monday (Lunedì dell'Angelo)
    try:
        from dateutil.easter import easter as _easter
        easter_sunday = _easter(dt.year)
        easter_monday = easter_sunday + timedelta(days=1)
        if dt.date() == easter_monday:
            return True
    except ImportError:
        pass

    return False

def is_market_session_active() -> bool:
    """Return True ONLY when the market is in pre-market or open phase.

    Used as the fail-closed gate for ALL LLM calls: when False, no LLM
    requests may be issued at all (no primary, no fallback, no retries).
    Fail-closed: returns False when the market phase cannot be determined.
    Result is cached for 30 seconds to avoid repeated calendar lookups.
    """
    return _should_use_primary_model(allow_open_positions_bypass=False)


def _should_use_primary_model(allow_open_positions_bypass: bool = False) -> bool:
    """Check if primary models should be used based on market status.

    Returns True if market is open or in pre-market session (within 60 mins of open).
    Returns False if market is closed (use fallback models only to save tokens).
    Result is cached for 30 seconds to avoid repeated calendar lookups.

    NOTE (user preference): open positions do NOT bypass this gate. LLM calls
    must not run outside pre-market/open hours even for "risk management".
    Set allow_open_positions_bypass=True only if a future code path needs the
    legacy behaviour — the default is now fail-closed for every caller.
    """
    global _primary_model_cache, _primary_model_cache_ts, _primary_model_cache_settings
    now = time.time()

    # Legacy carve-out: only honored when explicitly requested.
    # Default paths (all LLM calls) never take it: closed market = no LLM calls.
    if allow_open_positions_bypass:
        try:
            redis_client = get_redis_client()
            if redis_client.exists("trading:has_open_positions"):
                return True
        except Exception:
            pass

    current_settings = (
        settings.MARKET_TIMEZONE,
        settings.MARKET_OPEN_HOUR,
        settings.MARKET_OPEN_MINUTE,
        settings.MARKET_CLOSE_HOUR,
        settings.MARKET_CLOSE_MINUTE,
    )
    if (
        _primary_model_cache is not None
        and (now - _primary_model_cache_ts) < _PRIMARY_MODEL_CACHE_TTL
        and _primary_model_cache_settings == current_settings
    ):
        return _primary_model_cache

    from zoneinfo import ZoneInfo
    try:
        rome_tz = ZoneInfo(settings.MARKET_TIMEZONE)
        now_rome = datetime.now(timezone.utc).astimezone(rome_tz)
        today = now_rome.date()

        MARKET_OPEN_HOUR = settings.MARKET_OPEN_HOUR
        MARKET_OPEN_MINUTE = settings.MARKET_OPEN_MINUTE
        MARKET_CLOSE_HOUR = settings.MARKET_CLOSE_HOUR
        MARKET_CLOSE_MINUTE = settings.MARKET_CLOSE_MINUTE

        # Check if today is a trading day (weekday and not an Italian holiday)
        today_is_trading_day = today.weekday() < 5 and not _is_italian_holiday(now_rome)

        if not today_is_trading_day:
            result = False
        else:
            rome_minutes = now_rome.hour * 60 + now_rome.minute
            open_minutes = MARKET_OPEN_HOUR * 60 + MARKET_OPEN_MINUTE
            close_minutes = MARKET_CLOSE_HOUR * 60 + MARKET_CLOSE_MINUTE

            if open_minutes <= rome_minutes < close_minutes:
                result = True  # Market is open
            elif open_minutes - 60 <= rome_minutes < open_minutes:
                result = True  # Pre-market
            else:
                result = False  # Market is closed
    except Exception as e:
        logger.warning(
            f"_should_use_primary_model: could not determine market status "
            f"({type(e).__name__}: {e}); failing CLOSED (no LLM calls)."
        )
        result = False  # Fail-closed: never issue LLM calls when status is unknown

    _primary_model_cache = result
    _primary_model_cache_ts = now
    _primary_model_cache_settings = current_settings
    return result


def _get_fallback_config(model_type: str, provider: str = None) -> Tuple[Optional[str], List[str], Optional[str], Optional[str]]:
    """Return (provider, models, base_url, api_key) for the role fallback configuration.

    Returns (None, [], None, None) if no fallback is configured.
    If no explicit fallback provider is configured, defaults to the primary provider.
    """
    if model_type == "mind":
        fallback_provider = settings.LLM_MIND_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    elif model_type == "weak":
        fallback_provider = settings.LLM_WEAK_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    elif model_type == "sentiment":
        fallback_provider = settings.LLM_SENTIMENT_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider
    else:
        fallback_provider = settings.LLM_ACTUATOR_FALLBACK_PROVIDER or settings.LLM_FALLBACK_PROVIDER or provider

    if not fallback_provider:
        return (None, [], None, None)

    if fallback_provider == "openai":
        if model_type == "mind":
            fb_models = settings.OPENAI_MIND_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fb_base_url = settings.OPENAI_MIND_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fb_api_key = settings.OPENAI_MIND_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "weak":
            fb_models = settings.OPENAI_WEAK_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fb_base_url = settings.OPENAI_WEAK_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fb_api_key = settings.OPENAI_WEAK_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        elif model_type == "sentiment":
            fb_models = settings.OPENAI_SENTIMENT_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fb_base_url = settings.OPENAI_SENTIMENT_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fb_api_key = settings.OPENAI_SENTIMENT_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
        else:
            fb_models = settings.OPENAI_ACTUATOR_FALLBACK_MODEL or settings.OPENAI_FALLBACK_MODEL
            fb_base_url = settings.OPENAI_ACTUATOR_FALLBACK_BASE_URL or settings.OPENAI_FALLBACK_BASE_URL or settings.OPENAI_BASE_URL
            fb_api_key = settings.OPENAI_ACTUATOR_FALLBACK_API_KEY or settings.OPENAI_FALLBACK_API_KEY or settings.OPENAI_API_KEY
    elif fallback_provider == "ollama":
        if model_type == "mind":
            fb_models = settings.OLLAMA_MIND_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fb_base_url = settings.OLLAMA_MIND_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fb_api_key = settings.OLLAMA_MIND_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "weak":
            fb_models = settings.OLLAMA_WEAK_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fb_base_url = settings.OLLAMA_WEAK_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fb_api_key = settings.OLLAMA_WEAK_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        elif model_type == "sentiment":
            fb_models = settings.OLLAMA_SENTIMENT_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fb_base_url = settings.OLLAMA_SENTIMENT_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fb_api_key = settings.OLLAMA_SENTIMENT_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
        else:
            fb_models = settings.OLLAMA_ACTUATOR_FALLBACK_MODEL or settings.OLLAMA_FALLBACK_MODEL
            fb_base_url = settings.OLLAMA_ACTUATOR_FALLBACK_BASE_URL or settings.OLLAMA_FALLBACK_BASE_URL or settings.OLLAMA_BASE_URL
            fb_api_key = settings.OLLAMA_ACTUATOR_FALLBACK_API_KEY or settings.OLLAMA_FALLBACK_API_KEY or settings.OLLAMA_API_KEY
    else:
        raise ValueError(f"Unsupported fallback LLM provider: {fallback_provider}")

    if not fb_models:
        return (fallback_provider, [], fb_base_url, fb_api_key)

    if isinstance(fb_models, str):
        fb_models = [fb_models]
    return (fallback_provider, list(fb_models), fb_base_url, fb_api_key)


def _get_fallback_provider_config(model_type: str, provider: str = None):
    """Return (provider, model, base_url, api_key) for the fallback configuration.

    Returns (None, None, None, None) if no fallback is configured; picks one
    model at random when several fallback models are configured.
    """
    fallback_provider, fb_models, fb_base_url, fb_api_key = _get_fallback_config(model_type, provider)
    if not fallback_provider or not fb_models:
        return (None, None, None, None)

    fb_model = random.choice(fb_models)
    return (fallback_provider, fb_model, fb_base_url, fb_api_key)


async def get_cached_llm_response_async(
    prompt: str,
    system_prompt: str = "",
    ttl: Optional[int] = None,
    market_hash: str = None,
    model_type: str = "actuator",
    temperature: Optional[float] = None,
    symbol: Optional[str] = None,
    messages: Optional[List[Dict[str, str]]] = None,
    request_type: Optional[str] = None,
    force_primary_model: bool = False,
    reasoning_effort: str = "low",
) -> Optional[dict]:
    """
    Asynchronous wrapper for get_cached_llm_response.
    Runs the blocking LLM call in a dedicated thread pool to avoid blocking
    the event loop and exhausting the default executor.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _llm_executor,
        get_cached_llm_response,
        prompt,
        system_prompt,
        ttl,
        market_hash,
        model_type,
        temperature,
        symbol,
        messages,
        request_type,
        force_primary_model,
        reasoning_effort,
    )
