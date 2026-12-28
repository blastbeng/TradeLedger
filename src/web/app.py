import asyncio
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import signal
import time
import uuid
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Depends, Request, Response, APIRouter, Body
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from src.config.settings import settings
# Ready for next request
from src.utils.redis_client import get_redis_client, check_redis_connection, is_redis_available
from src.llm.prompts import get_cached_news_summary
from src.exchanges.market_data import get_quotes, get_multi_timeframe_bars
from src.database import get_all_discovered_symbols, get_signals, get_llm_metrics_summary, get_llm_metrics_timeseries, reset_llm_metrics, get_news_for_symbol, get_llm_decision_quality_metrics, get_all_blacklisted_models, update_manual_isin, clear_all_blacklisted_models, reset_llm_decision_quality, get_isin_map_from_db, get_decision_cache_summary
from src.llm.cache import get_model_failure_stats
from src.utils.symbol_utils import is_btp_isin
from src.trading.engine_utils import format_symbol_display
from src.web.session_store import MemorySessionStore
from typing import Optional, List
from pydantic import BaseModel

logger = logging.getLogger(__name__)

_SESSION_TTL_SECONDS = 86400
# In-process copy of session/CSRF tokens so login keeps working while Redis is
# unreachable instead of looping back to the login overlay with 401s.
_memory_sessions = MemorySessionStore(max_entries=1000)


async def _store_session_token(key: str, value: str) -> None:
    """Persist a session/CSRF token to Redis and the in-process fallback."""
    _memory_sessions.set(key, value, _SESSION_TTL_SECONDS)
    if not is_redis_available():
        logger.warning(
            "Redis unavailable: web %s kept in-process only (lost on process restart)",
            key.split(":", 1)[0],
        )
        return
    try:
        redis = get_redis_client()
        await asyncio.to_thread(redis.set, key, value, ex=_SESSION_TTL_SECONDS)
    except Exception as e:
        logger.warning(
            "Redis session write failed (%s: %s); using in-process session store",
            type(e).__name__, e,
        )


async def _load_session_token(key: str) -> Optional[str]:
    """Read a session/CSRF token from Redis, falling back to process memory."""
    if is_redis_available():
        try:
            redis = get_redis_client()
            value = await asyncio.to_thread(redis.get, key)
            if value:
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                return value
        except Exception as e:
            logger.warning(
                "Redis session read failed (%s: %s); checking in-process session store",
                type(e).__name__, e,
            )
    return _memory_sessions.get(key)


async def _delete_session_tokens(*keys: str) -> None:
    """Remove session/CSRF tokens from both the in-process store and Redis."""
    _memory_sessions.delete(*keys)
    if not is_redis_available():
        return
    try:
        redis = get_redis_client()
        await asyncio.to_thread(redis.delete, *keys)
    except Exception as e:
        logger.warning(
            "Redis session delete failed (%s: %s); token removed in-process only",
            type(e).__name__, e,
        )

# Retained references to fire-and-forget tasks so they cannot be garbage-collected
# mid-flight and their exceptions are observed/logged.
_background_tasks: set = set()

_RESTART_SHUTDOWN_DELAY_SECONDS = 0.25

_SYMBOL_TICKER_PATTERN = re.compile(r"^[A-Z0-9]{1,15}(?:\.[A-Z0-9]{1,4})?$")
_SYMBOL_QUOTE_PATTERN = re.compile(r"^[A-Z0-9]{2,6}$")


def _track_background_task(task: asyncio.Task) -> asyncio.Task:
    """Retain a background task and log any unhandled exception on completion."""
    _background_tasks.add(task)

    def _on_done(done_task: asyncio.Task) -> None:
        _background_tasks.discard(done_task)
        try:
            exc = done_task.exception()
        except asyncio.CancelledError:
            return
        if exc is not None:
            logger.error("Background web task failed: %s", exc, exc_info=exc)

    task.add_done_callback(_on_done)
    return task


def _validate_symbol_path(symbol: str) -> str:
    """Validate a symbol path parameter before any market-data or LLM work.

    Accepts Borsa Italiana tickers (optionally with exchange suffix, e.g. `.MI`),
    UCITS ETF tickers, and BTP ISINs, each optionally with a `/QUOTE` suffix.
    Raises HTTP 400 (fail closed) for anything else.
    """
    candidate = (symbol or "").strip().upper()
    if not candidate or len(candidate) > 32:
        raise HTTPException(status_code=400, detail="Invalid symbol")
    parts = candidate.split("/")
    if len(parts) > 2:
        raise HTTPException(status_code=400, detail="Invalid symbol")
    base = parts[0]
    if len(parts) == 2 and not _SYMBOL_QUOTE_PATTERN.match(parts[1]):
        raise HTTPException(status_code=400, detail="Invalid symbol")
    if is_btp_isin(base):
        return candidate
    if not _SYMBOL_TICKER_PATTERN.match(base):
        raise HTTPException(status_code=400, detail="Invalid symbol")
    return candidate


def _resolve_rate_limit_client_ip(request: Request) -> str:
    """Resolve the client IP used for rate limiting.

    X-Forwarded-For is honoured ONLY when WEB_TRUST_PROXY_HEADERS is enabled;
    otherwise the socket peer address is used so clients cannot spoof buckets.
    """
    if settings.WEB_TRUST_PROXY_HEADERS:
        forwarded = request.headers.get("x-forwarded-for", "")
        first = forwarded.split(",")[0].strip() if forwarded else ""
        if first:
            try:
                return str(ipaddress.ip_address(first))
            except ValueError:
                logger.warning("Ignoring malformed X-Forwarded-For value for rate limiting")
    return request.client.host if request.client else "unknown"


def _request_graceful_shutdown() -> None:
    """Signal the process to run its graceful shutdown path (SIGTERM)."""
    logger.warning("Restart requested via /restart: sending SIGTERM to self for graceful shutdown")
    os.kill(os.getpid(), signal.SIGTERM)

# Rate limiting configuration is read fresh from settings in the middleware
# so that settings.reload() takes effect immediately without restart.

async def _get_display_symbol(engine, symbol: str, timeframe: Optional[str] = None) -> str:
    """Return a formatted display string for the given symbol and timeframe."""
    try:
        name = await engine._market_data_manager.get_stock_name(symbol)
    except Exception as e:
        logger.debug(f"_get_display_symbol: failed to get stock name for {symbol}: {type(e).__name__}: {e}")
        name = symbol.split("/")[0] if "/" in symbol else symbol
    return format_symbol_display(symbol, name, timeframe)

class ManualTradeRequest(BaseModel):
    ticker: str
    side: str  # "buy" or "sell"
    quantity: float
    money_spent: float
    fee: float = 0.0

class UpdateISINRequest(BaseModel):
    symbol: str
    isin: Optional[str] = None

class ClearISINRequest(BaseModel):
    symbols: List[str]

def _resolve_llm_role_settings(role: str):
    """Resolve provider, model, and base URL for a given LLM role (mind, actuator, weak)."""
    role_upper = role.upper()
    provider = getattr(settings, f"LLM_{role_upper}_PROVIDER", "") or settings.LLM_PROVIDER
    if provider == "ollama":
        model = getattr(settings, f"OLLAMA_{role_upper}_MODEL", None)
        url = getattr(settings, f"OLLAMA_{role_upper}_BASE_URL", None) or settings.OLLAMA_BASE_URL
    elif provider == "openai":
        model = getattr(settings, f"OPENAI_{role_upper}_MODEL", None)
        url = getattr(settings, f"OPENAI_{role_upper}_BASE_URL", None) or settings.OPENAI_BASE_URL
    else:
        model = None
        url = None
    return provider, model, url

_auth_disabled_warned = False


def _web_auth_configured() -> bool:
    return bool(settings.WEB_USERNAME and settings.WEB_PASSWORD)


def _web_auth_bypass_enabled() -> bool:
    """Return True only when the operator explicitly disabled web auth.

    Logs once when the insecure opt-out is active so operators can spot it in
    startup/request logs without flooding logs on every request.
    """
    global _auth_disabled_warned
    if settings.WEB_AUTH_DISABLED:
        if not _auth_disabled_warned:
            logger.warning(
                "WEB_AUTH_DISABLED is enabled: /api/v1/* endpoints are unauthenticated (insecure)."
            )
            _auth_disabled_warned = True
        return True
    _auth_disabled_warned = False
    return False


def _web_auth_not_configured_error() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail=(
            "Web authentication is not configured: set WEB_USERNAME and WEB_PASSWORD, "
            "or explicitly set WEB_AUTH_DISABLED=true to run the web API unauthenticated."
        ),
    )


async def verify_auth(request: Request):
    """Verify the user is authenticated via a session cookie.

    Fail-closed: when WEB_USERNAME/WEB_PASSWORD are unset, protected endpoints
    return 503 unless the operator explicitly set WEB_AUTH_DISABLED=true.
    """
    if _web_auth_bypass_enabled():
        return True
    if not _web_auth_configured():
        raise _web_auth_not_configured_error()

    token = request.cookies.get("session_token")
    if not token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    session = await _load_session_token(f"session:{token}")
    if not session:
        raise HTTPException(status_code=401, detail="Invalid or expired session")

    return True

async def verify_csrf(request: Request):
    """Verify the CSRF token from the X-CSRF-Token header matches the csrf_token cookie and the session."""
    if _web_auth_bypass_enabled():
        return True
    if not _web_auth_configured():
        raise _web_auth_not_configured_error()

    session_token = request.cookies.get("session_token")
    cookie_token = request.cookies.get("csrf_token")
    header_token = request.headers.get("X-CSRF-Token")

    if not session_token or not cookie_token or not header_token:
        raise HTTPException(status_code=403, detail="CSRF token missing or invalid")

    if not secrets.compare_digest(cookie_token, header_token):
        raise HTTPException(status_code=403, detail="CSRF token invalid")

    stored_csrf = await _load_session_token(f"csrf:{session_token}")
    if not stored_csrf:
        raise HTTPException(status_code=403, detail="CSRF token invalid")

    if isinstance(stored_csrf, bytes):
        stored_csrf = stored_csrf.decode('utf-8')

    if not secrets.compare_digest(stored_csrf, cookie_token):
        raise HTTPException(status_code=403, detail="CSRF token invalid")

    return True

app = FastAPI(title="Trade Ledger")

@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = _resolve_rate_limit_client_ip(request)
    now = time.time()
    redis = get_redis_client()
    rate_limit_key = f"rate_limit:{client_ip}"
    global_rate_limit_key = "rate_limit:global"

    # Read rate limit settings fresh each request so settings.reload() takes effect immediately
    rate_limit_requests = settings.WEB_RATE_LIMIT_REQUESTS
    rate_limit_window = settings.WEB_RATE_LIMIT_WINDOW
    global_rate_limit_requests = rate_limit_requests * 10

    try:
        # Remove timestamps older than the window for both keys
        await asyncio.to_thread(redis.zremrangebyscore, rate_limit_key, 0, now - rate_limit_window)
        await asyncio.to_thread(redis.zremrangebyscore, global_rate_limit_key, 0, now - rate_limit_window)

        # Count current requests in the window
        count = await asyncio.to_thread(redis.zcard, rate_limit_key)
        global_count = await asyncio.to_thread(redis.zcard, global_rate_limit_key)

        if count >= rate_limit_requests or global_count >= global_rate_limit_requests:
            return JSONResponse(status_code=429, content={"detail": "Too Many Requests"})

        # Add current request timestamp and set expiration
        # Use a unique member (uuid) to avoid collisions if two requests happen at the exact same time
        request_id = uuid.uuid4().hex
        await asyncio.to_thread(redis.zadd, rate_limit_key, {request_id: now})
        await asyncio.to_thread(redis.expire, rate_limit_key, rate_limit_window)

        await asyncio.to_thread(redis.zadd, global_rate_limit_key, {request_id: now})
        await asyncio.to_thread(redis.expire, global_rate_limit_key, rate_limit_window)
    except Exception as e:
        # Fail-open if Redis is unavailable
        logger.warning(f"Rate limiter failed, allowing request: {e}")
        response = await call_next(request)
        return response

    response = await call_next(request)
    return response

public_router = APIRouter(prefix="/api/v1")
http_router = APIRouter(prefix="/api/v1", dependencies=[Depends(verify_auth)])

@public_router.post("/login")
async def login(request: Request, response: Response, credentials: dict = Body(...)):
    """Authenticate the user and set a session cookie."""
    username = str(credentials.get("username", "") or "").strip()
    password = str(credentials.get("password", "") or "").strip()
    if not (settings.WEB_USERNAME and settings.WEB_PASSWORD and
            secrets.compare_digest(username, settings.WEB_USERNAME) and
            secrets.compare_digest(password, settings.WEB_PASSWORD)):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = secrets.token_urlsafe(32)
    await _store_session_token(f"session:{token}", "1")
    response.set_cookie(
        key="session_token", value=token, httponly=True, samesite="lax",
        secure=settings.WEB_COOKIE_SECURE, max_age=86400,
    )

    # Generate and set CSRF token, tied to the session
    csrf_token = secrets.token_urlsafe(32)
    await _store_session_token(f"csrf:{token}", csrf_token)
    response.set_cookie(
        key="csrf_token", value=csrf_token, httponly=False, samesite="lax",
        secure=settings.WEB_COOKIE_SECURE, max_age=86400,
    )

    return {"status": "ok", "csrf_token": csrf_token}

@public_router.post("/logout", dependencies=[Depends(verify_csrf)])
async def logout(request: Request, response: Response):
    """Clear the session cookie and invalidate the token."""
    token = request.cookies.get("session_token")
    if token:
        await _delete_session_tokens(f"session:{token}", f"csrf:{token}")
    response.delete_cookie("session_token")
    response.delete_cookie("csrf_token")
    return {"status": "ok"}

# Serve static files (dashboard)
app.mount("/static", StaticFiles(directory="src/web/static"), name="static")

@app.get("/")
async def root():
    return FileResponse("src/web/static/index.html")

# Unauthenticated health endpoint for the Docker healthcheck (curl /health).
# Registered directly on the app so it cannot be shadowed by the authed /api/v1 router.
@app.get("/health", include_in_schema=False)
async def docker_health():
    return PlainTextResponse("ok" if _engine is not None else "starting", status_code=200 if _engine is not None else 503)

@app.get("/sw.js")
async def service_worker():
    return FileResponse("src/web/static/sw.js", media_type="application/javascript")

@app.get("/icon-{size}.png")
async def icon_png(size: int):
    """Generate PNG PWA icons on-the-fly (Chrome Android requires PNG icons for installability)."""
    try:
        from PIL import Image, ImageDraw
        import io
        
        size = max(48, min(size, 512))
        
        img = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        radius = size // 6
        bg = Image.new('RGBA', (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(bg)
        draw.rounded_rectangle([0, 0, size-1, size-1], radius=radius, fill=(11, 14, 20, 255))
        img = bg
        
        draw = ImageDraw.Draw(img)
        margin = size // 6
        x0, y0 = margin, size - margin
        x1, y1 = size // 3, size // 2
        x2, y2 = size // 2, size * 2 // 3
        x3, y3 = size - margin, margin
        
        line_width = max(2, size // 32)
        draw.line([(x0, y0), (x1, y1), (x2, y2), (x3, y3)], fill=(88, 166, 255, 255), width=line_width)
        
        dot_radius = max(3, size // 40)
        for px, py in [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]:
            draw.ellipse([px-dot_radius, py-dot_radius, px+dot_radius, py+dot_radius], fill=(63, 185, 80, 255))
        
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        buf.seek(0)
        return Response(content=buf.read(), media_type="image/png")
    except ImportError:
        import base64
        transparent_png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
        )
        return Response(content=transparent_png, media_type="image/png")

# Global engine reference
_engine = None

# WebSocket payload cache – shared across all connected clients to avoid
# redundant API calls and SQLite queries when multiple tabs are open.
_ws_payload_cache: Optional[dict] = None
_ws_payload_cache_time: float = 0.0

def invalidate_ws_payload_cache():
    """Clear the WebSocket payload cache so clients get fresh data immediately."""
    global _ws_payload_cache, _ws_payload_cache_time
    _ws_payload_cache = None
    _ws_payload_cache_time = 0.0

def set_engine(engine):
    global _engine
    _engine = engine
    logger.info("Trading engine attached to web server")

def get_engine():
    if _engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return _engine

@http_router.get("/health")
async def health():
    redis_ok = check_redis_connection()
    from src.llm.llm_client import check_llm_health
    llm_health = await run_in_threadpool(check_llm_health)
    mind_ok = llm_health.get("mind", {}).get("status") == "connected"
    actuator_ok = llm_health.get("actuator", {}).get("status") == "connected"
    weak_ok = llm_health.get("weak", {}).get("status") == "connected"
    all_ok = redis_ok and mind_ok and actuator_ok and weak_ok
    return {
        "status": "ok" if all_ok else "degraded",
        "redis": "connected" if redis_ok else "disconnected",
        "llm_mind": llm_health.get("mind", {}),
        "llm_actuator": llm_health.get("actuator", {}),
        "llm_weak": llm_health.get("weak", {}),
    }

@http_router.get("/status")
async def status():
    engine = get_engine()
    redis = get_redis_client()
    paused_raw = await asyncio.to_thread(redis.get, "trading:paused")
    paused = paused_raw == "1"
    market_open = await engine._is_market_open()
    clock = await engine._market_data_manager.get_clock()
    market_phase = getattr(clock, "phase", None) if clock else None
    status = "ACTIVE" if market_open else "INACTIVE"

    current_symbols = []
    base_symbols = [entry["symbol"].split("/")[0] for entry in engine.current_symbols]
    isin_map = await run_in_threadpool(get_isin_map_from_db, base_symbols)
    for entry in engine.current_symbols:
        entry_copy = dict(entry)
        entry_copy["display"] = await _get_display_symbol(engine, entry["symbol"], entry.get("timeframe"))
        base_sym = entry["symbol"].split("/")[0]
        if not is_btp_isin(base_sym):
            entry_copy["isin"] = isin_map.get(base_sym)
        current_symbols.append(entry_copy)

    # Fetch batch quotes for position symbols
    pos_symbols = {sym.split("/")[0] for sym in engine.positions.keys()}
    pos_quotes = {}
    if pos_symbols:
        try:
            pos_quotes = await engine._market_data_manager._get_quotes_async(
                list(pos_symbols), timeout=15.0
            )
        except Exception as e:
            logger.warning(f"Status batch quote fetch failed for positions: {type(e).__name__}: {e}")

    positions = {}
    for sym, pos in engine.positions.items():
        pos_copy = dict(pos)
        pos_copy["display_symbol"] = await _get_display_symbol(engine, sym, pos.get("timeframe"))
        base_sym = sym.split("/")[0]
        ticker = pos_quotes.get(base_sym)
        current_price = ticker.get("last") if ticker else None
        pos_copy["current_price"] = current_price
        if current_price is not None and pos.get("price") and pos.get("amount"):
            pnl = (current_price - pos["price"]) * pos["amount"]
            pnl_pct = ((current_price - pos["price"]) / pos["price"]) * 100
            pos_copy["unrealized_pnl"] = pnl
            pos_copy["unrealized_pnl_pct"] = pnl_pct
            pos_copy["position_value"] = pos["amount"] * current_price
        else:
            pos_copy["unrealized_pnl"] = None
            pos_copy["unrealized_pnl_pct"] = None
            pos_copy["position_value"] = None
        positions[sym] = pos_copy

    balances = await run_in_threadpool(engine.trader.fetch_balance)
    
    # Fetch base currency conversion rates for balances
    base_currency = engine.base_currency
    forex_symbols = [f"{cur}{base_currency}=X" for cur in balances if cur != base_currency]
    base_rates = {}
    if forex_symbols:
        try:
            quotes = await engine._market_data_manager._get_quotes_async(forex_symbols, timeout=15.0)
            for sym, q in quotes.items():
                if q and q.get("last"):
                    cur = sym.replace(f"{base_currency}=X", "")
                    base_rates[cur] = q["last"]
        except Exception as e:
            logger.warning(f"Status {base_currency} rate fetch failed: {type(e).__name__}: {e}")

    balances_base = {}
    for cur, amt in balances.items():
        if cur == base_currency:
            balances_base[cur] = amt
        else:
            rate = base_rates.get(cur)
            if rate:
                balances_base[cur] = amt * rate
            else:
                balances_base[cur] = None

    queued_orders_payload = [
        {k: v for k, v in q.items() if k != "signal"}
        for q in engine.queued_orders
    ]
    return {
        "current_symbols": current_symbols,
        "positions": positions,
        "balances": balances,
        "balances_base": balances_base,
        "base_currency": engine.base_currency,
        "paused": paused,
        "market_open": market_open,
        "market_phase": market_phase,
        "status": status,
        "queued_orders": queued_orders_payload,
        "redis_available": is_redis_available(),
    }

@http_router.get("/trades")
async def trades(limit: int = 0):
    engine = get_engine()
    open_trades = await engine.event_bus.request("get_open_trades")

    # Batch-fetch current prices for all symbols (like Telegram does)
    all_price_symbols = set()
    for t in open_trades:
        all_price_symbols.add(t['symbol'].split("/")[0])
    batch_quotes = {}
    if all_price_symbols:
        try:
            batch_quotes = await engine._market_data_manager._get_quotes_async(list(all_price_symbols), timeout=15.0)
        except Exception as e:
            logger.warning(f"Batch quote fetch failed for trades: {type(e).__name__}: {e}")

    # Enrich trades with position data (SL/TP, trailing stops, etc.) from engine.positions
    enriched_trades = []
    for t in open_trades:
        t_copy = dict(t)
        t_copy["display_symbol"] = await _get_display_symbol(engine, t["symbol"], t.get("timeframe"))

        # Add current price from batch quotes
        base_sym = t['symbol'].split("/")[0]
        ticker = batch_quotes.get(base_sym)
        current_price = ticker.get('last') if ticker else None
        t_copy["current_price"] = current_price

        # Enrich with position data
        pos = engine.positions.get(t['symbol'])
        if pos:
            t_copy["stop_loss"] = pos.get('stop_loss')
            t_copy["take_profit"] = pos.get('take_profit')
            t_copy["entry_order_type"] = pos.get('entry_order_type')
            t_copy["trailing_stop"] = pos.get('trailing_stop')
            t_copy["trailing_stop_distance_pct"] = pos.get('trailing_stop_distance_pct')
            t_copy["trailing_stop_activation_pct"] = pos.get('trailing_stop_activation_pct')
            t_copy["max_hold_time_seconds"] = pos.get('max_hold_time_seconds')
            t_copy["timestamp"] = pos.get('timestamp')  # position timestamp
            t_copy["stop_loss_order_id"] = pos.get('stop_loss_order_id')
            t_copy["stop_loss_order_type"] = pos.get('stop_loss_order_type')
            t_copy["take_profit_order_id"] = pos.get('take_profit_order_id')

            # Calculate P&L with current price if available
            if current_price is not None:
                pnl = (current_price - t['price']) * t['amount']
                pnl_pct = ((current_price - t['price']) / t['price']) * 100 if t['price'] else 0
                t_copy["unrealized_pnl"] = pnl
                t_copy["unrealized_pnl_pct"] = pnl_pct
                t_copy["position_value"] = t['amount'] * current_price

        enriched_trades.append(t_copy)

    return {"trades": enriched_trades}

@http_router.get("/profit")
async def profit():
    engine = get_engine()
    return await engine.event_bus.request("get_profit_summary")

@http_router.get("/performance")
async def performance():
    engine = get_engine()
    perf = await engine.get_performance_summary()
    if perf.get("rows"):
        async def _add_display_to_row(row):
            row["display_symbol"] = await _get_display_symbol(engine, row["symbol"], row.get("timeframe"))
            return row
        perf["rows"] = await asyncio.gather(*[_add_display_to_row(row) for row in perf["rows"]])
    if perf.get("total"):
        total = perf["total"]
        total["display_symbol"] = "TOTAL"
    return perf

@http_router.get("/market-status")
async def market_status_api():
    redis = get_redis_client()
    market_status = None
    try:
        market_status_raw = await asyncio.to_thread(redis.get, "market:status")
        if market_status_raw:
            market_status = json.loads(market_status_raw)
    except Exception as e:
        logger.warning(f"market_status_api: failed to read market status from Redis: {type(e).__name__}: {e}")
    return market_status or {}

@http_router.get("/risk")
async def risk():
    engine = get_engine()
    return await engine.event_bus.request("get_risk_metrics")

@http_router.get("/news")
async def news():
    engine = get_engine()
    symbols = engine.current_symbols
    if not symbols:
        return []

    async def _fetch_news_entry(entry):
        symbol = entry["symbol"]
        base_symbol = symbol.split("/")[0] if "/" in symbol else symbol
        articles = await run_in_threadpool(get_news_for_symbol, base_symbol, max_age_seconds=settings.NEWS_CACHE_TTL_SECONDS)
        if not articles:
            return None
        try:
            news_data = await run_in_threadpool(get_cached_news_summary, symbol)
            summary = news_data["summary"]
        except Exception as e:
            logger.warning(f"news: failed to generate summary for {symbol}: {type(e).__name__}: {e}")
            summary = "Could not generate summary."
        display = await _get_display_symbol(engine, symbol, entry.get("timeframe"))
        return {"symbol": symbol, "display_symbol": display, "summary": summary}

    result = await asyncio.gather(*[_fetch_news_entry(entry) for entry in symbols])
    # Filter out entries with no news or error summaries
    filtered_result = [
        item for item in result
        if item and item.get("summary") and item["summary"] != "Could not generate summary."
    ]
    return filtered_result

@http_router.get("/messages")
async def messages():
    redis = get_redis_client()
    raw_messages = await asyncio.to_thread(redis.lrange, "web:messages", 0, -1)
    messages = []
    for raw in raw_messages:
        try:
            msg = json.loads(raw)
            messages.append(msg)
        except (json.JSONDecodeError, TypeError) as e:
            logger.debug(f"messages: failed to parse raw message: {e}")
    return messages

@http_router.get("/logs")
async def logs(limit: int = 200):
    """Return the most recent log entries from Redis."""
    limit = max(1, min(limit, 500))
    redis = get_redis_client()
    try:
        raw = await asyncio.to_thread(redis.lrange, "logs:recent", 0, limit - 1)
        entries = []
        for item in raw:
            try:
                entries.append(json.loads(item))
            except (json.JSONDecodeError, TypeError) as e:
                logger.debug(f"logs: failed to parse log entry: {e}")
        return entries
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.get("/history")
async def history(limit: int = 50):
    limit = max(1, min(limit, 200))
    engine = get_engine()
    trades = engine.trade_history[-limit:]
    if trades:
        async def _add_display_to_trade(t):
            t["display_symbol"] = await _get_display_symbol(engine, t["symbol"], t.get("timeframe"))
            return t
        trades = await asyncio.gather(*[_add_display_to_trade(t) for t in trades])
    return trades

@http_router.post("/pause", dependencies=[Depends(verify_csrf)])
async def pause():
    engine = get_engine()
    redis = engine.redis
    from src.utils.pause_utils import set_trading_pause
    await asyncio.to_thread(set_trading_pause, redis, "manual", set_pause_start=False)
    return {"status": "paused"}

@http_router.post("/resume", dependencies=[Depends(verify_csrf)])
async def resume():
    engine = get_engine()
    if not await engine._is_market_open():
        raise HTTPException(status_code=400, detail="Cannot resume: market is currently closed")
    redis = engine.redis
    from src.utils.pause_utils import clear_trading_pause_keys
    await asyncio.to_thread(clear_trading_pause_keys, redis)
    return {"status": "resumed"}

@http_router.post("/sell", dependencies=[Depends(verify_csrf)])
async def sell(symbol: str = None):
    engine = get_engine()
    if not await engine._is_market_open():
        raise HTTPException(status_code=400, detail="Cannot sell: market is currently closed")
    invalidate_ws_payload_cache()
    if symbol:
        _track_background_task(asyncio.create_task(engine.sell_position(symbol)))
        return {"status": f"selling {symbol}"}
    else:
        _track_background_task(asyncio.create_task(engine.sell_all_positions()))
        return {"status": "selling all"}

@http_router.post("/manual-trade", dependencies=[Depends(verify_csrf)])
async def manual_trade(req: ManualTradeRequest):
    engine = get_engine()
    invalidate_ws_payload_cache()
    if not await engine._is_market_open():
        raise HTTPException(status_code=400, detail="Cannot log manual trade: market is currently closed")
    req.side = req.side.lower().strip()
    if req.side not in ("buy", "sell"):
        raise HTTPException(status_code=400, detail="Side must be 'buy' or 'sell'")
    if req.quantity <= 0:
        raise HTTPException(status_code=400, detail="Quantity must be positive")
    if req.money_spent <= 0:
        raise HTTPException(status_code=400, detail="Money spent must be positive")

    # Validate ticker against discovered symbols (case-insensitive)
    # Strip exchange suffix (e.g., .MI) and pair base (e.g., /USD) for comparison
    known_symbols = await run_in_threadpool(get_all_discovered_symbols)
    base_ticker = req.ticker.split("/")[0].split(".")[0].upper()
    if not any(s.get("symbol", "").upper() == base_ticker for s in known_symbols):
        raise HTTPException(status_code=400, detail=f"Unknown ticker: {req.ticker}. Please use a valid discovered symbol.")

    # Validate price against current market conditions
    try:
        quotes = await engine._market_data_manager._get_quotes_async([base_ticker], timeout=15.0)
        q = quotes.get(base_ticker)
        if q and q.get("last"):
            implied_price = req.money_spent / req.quantity
            current_price = q["last"]
            # Allow 10% deviation to account for slight price movements
            if abs(implied_price - current_price) / current_price > 0.10:
                raise HTTPException(
                    status_code=400,
                    detail=f"Implied price {implied_price:.2f} deviates more than 10% from current market price {current_price:.2f}"
                )
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"manual_trade: failed to fetch market price for {base_ticker}: {type(e).__name__}: {e}")
        raise HTTPException(status_code=503, detail="Could not verify market price for ticker")

    result = await engine.log_manual_trade(req.ticker, req.side, req.quantity, req.money_spent, req.fee)
    return result

@http_router.get("/manual-trades")
async def get_manual_trades():
    engine = get_engine()
    manual = [t for t in engine.trade_history if t.get("note") == "manual"]
    for t in manual:
        t["display_symbol"] = t["symbol"]
    return manual

@http_router.get("/discovered-symbols")
async def discovered_symbols_api():
    """Return all discovered symbols for frontend autocomplete."""
    symbols = await run_in_threadpool(get_all_discovered_symbols)
    return [{"symbol": s.get("symbol"), "name": s.get("name", ""), "isin": s.get("isin"), "manual_isin": s.get("manual_isin"), "asset_type": s.get("asset_type"), "country": s.get("country"), "candle_count": s.get("candle_count", 0)} for s in symbols]

@http_router.post("/update-isin", dependencies=[Depends(verify_csrf)])
async def update_isin(req: UpdateISINRequest):
    """Update the manual ISIN for a specific symbol."""
    await run_in_threadpool(update_manual_isin, req.symbol, req.isin)
    return {"status": "ok"}

@http_router.post("/clear-isin", dependencies=[Depends(verify_csrf)])
async def clear_isin(req: ClearISINRequest):
    """Clear the manual ISIN for a list of symbols."""
    for sym in req.symbols:
        await run_in_threadpool(update_manual_isin, sym, None)
    return {"status": "ok"}

@http_router.get("/signals")
async def signals(page: int = 1, limit: int = 5):
    if page < 1:
        page = 1
    limit = max(1, min(limit, 100))
    offset = (page - 1) * limit
    return await run_in_threadpool(get_signals, limit, offset)

@http_router.post("/reload", dependencies=[Depends(verify_csrf)])
async def reload():
    await run_in_threadpool(settings.reload)
    return {"status": "reloaded"}

@http_router.post("/force-reeval", dependencies=[Depends(verify_csrf)])
async def force_reeval():
    engine = get_engine()
    invalidate_ws_payload_cache()
    engine.trigger_symbol_reevaluation(force=True)
    return {"status": "Forced re-evaluation triggered"}

@http_router.post("/force-download", dependencies=[Depends(verify_csrf)])
async def force_download():
    engine = get_engine()
    _track_background_task(asyncio.create_task(engine.force_download_tracked_symbols()))
    return {"status": "Force download of tracked symbols OHLCV data triggered"}

@http_router.post("/force-backfill", dependencies=[Depends(verify_csrf)])
async def force_backfill():
    engine = get_engine()
    _track_background_task(asyncio.create_task(engine.force_download_all_assets()))
    return {"status": "Force backfill of all discovered symbols triggered"}

@http_router.post("/restart", dependencies=[Depends(verify_csrf)])
async def restart():
    """
    Request a graceful process restart.

    The HTTP response is returned first; shortly after, SIGTERM is sent to this
    process so main.py runs its normal shutdown path (stops the engine, flushes
    state, closes the server/pool). Docker's restart policy then brings the
    container back up. No sys.exit() inside the async handler.
    """
    get_engine()
    loop = asyncio.get_running_loop()
    loop.call_later(_RESTART_SHUTDOWN_DELAY_SECONDS, _request_graceful_shutdown)
    return {"status": "restarting"}

@http_router.get("/config")
def config():
    mind_provider, mind_model, _ = _resolve_llm_role_settings("mind")
    actuator_provider, actuator_model, _ = _resolve_llm_role_settings("actuator")
    weak_provider, weak_model, _ = _resolve_llm_role_settings("weak")

    return {
        "trading_mode": settings.TRADING_MODE,
        "base_currency": settings.BASE_CURRENCY,
        "max_symbols": settings.MAX_SYMBOLS,
        "llm_mind_provider": mind_provider,
        "llm_mind_model": mind_model,
        "llm_actuator_provider": actuator_provider,
        "llm_actuator_model": actuator_model,
        "llm_weak_provider": weak_provider,
        "llm_weak_model": weak_model,
        "web_port": settings.WEB_PORT,
    }

@http_router.get("/ohlcv/{symbol:path}")
async def ohlcv(symbol: str, timeframe: str = "1h", limit: int = 24):
    limit = max(1, min(limit, 1000))
    engine = get_engine()
    base_symbol = symbol.split("/")[0]
    try:
        bars = await asyncio.to_thread(
            get_multi_timeframe_bars, base_symbol, [timeframe], limit=limit
        )
        candles = bars.get(timeframe, [])
        result = []
        for candle in candles:
            # Sanitize non-finite floats (NaN, Infinity) to None for JSON compliance
            def _sanitize(v):
                if isinstance(v, float) and not math.isfinite(v):
                    return None
                return v
            result.append({
                "timestamp": candle[0],
                "open": _sanitize(candle[1]),
                "high": _sanitize(candle[2]),
                "low": _sanitize(candle[3]),
                "close": _sanitize(candle[4]),
                "volume": _sanitize(candle[5]),
            })
        return {"symbol": symbol, "timeframe": timeframe, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.get("/ticker/{symbol:path}")
async def ticker(symbol: str):
    engine = get_engine()
    base_symbol = symbol.split("/")[0]
    try:
        quotes = await engine._market_data_manager._get_quotes_async([base_symbol], timeout=15.0)
        q = quotes.get(base_symbol)
        if q:
            return {
                "symbol": symbol,
                "last": q.get("last"),
                "bid": q.get("bid"),
                "ask": q.get("ask"),
                "change_24h": q.get("change_24h"),
                "percentage": q.get("percentage"),
            }
    except Exception as e:
        logger.warning(f"REST ticker fetch failed for {symbol}: {type(e).__name__}: {e}")
    return {
        "symbol": symbol,
        "last": None,
        "bid": None,
        "ask": None,
        "change_24h": None,
        "percentage": None,
    }

@http_router.get("/tickers")
async def tickers(symbols: str = ""):
    """Return quotes for a comma-separated list of symbols."""
    if not symbols:
        return {}
    engine = get_engine()
    full_symbol_list = [s.strip() for s in symbols.split(",") if s.strip()]
    base_symbol_list = [s.split("/")[0] for s in full_symbol_list]
    result = {}
    try:
        quotes = await engine._market_data_manager._get_quotes_async(base_symbol_list, timeout=15.0)
        for full_sym, base_sym in zip(full_symbol_list, base_symbol_list):
            q = quotes.get(base_sym)
            if q:
                result[full_sym] = {
                    "last": q.get("last"),
                    "bid": q.get("bid"),
                    "ask": q.get("ask"),
                    "change_24h": q.get("change_24h"),
                    "percentage": q.get("percentage"),
                }
            else:
                result[full_sym] = {"last": None, "bid": None, "ask": None, "change_24h": None, "percentage": None}
    except Exception as e:
        logger.warning(f"REST tickers fetch failed: {type(e).__name__}: {e}")
        for full_sym in full_symbol_list:
            result[full_sym] = {"last": None, "bid": None, "ask": None, "change_24h": None, "percentage": None}
    return result

@http_router.get("/llm-metrics")
async def llm_metrics(model_filter: str = "all"):
    """Return aggregated LLM metrics for the dashboard."""
    try:
        data = await run_in_threadpool(get_llm_metrics_summary, model_filter)
        
        mind_provider, mind_model, mind_url = _resolve_llm_role_settings("mind")
        actuator_provider, actuator_model, actuator_url = _resolve_llm_role_settings("actuator")
        weak_provider, weak_model, weak_url = _resolve_llm_role_settings("weak")
        
        data["mind_provider"] = mind_provider
        data["mind_model"] = mind_model
        data["mind_provider_url"] = mind_url or ""
        
        data["actuator_provider"] = actuator_provider
        data["actuator_model"] = actuator_model
        data["actuator_provider_url"] = actuator_url or ""
        
        data["weak_provider"] = weak_provider
        data["weak_model"] = weak_model
        data["weak_provider_url"] = weak_url or ""

        data["blacklisted_models"] = await run_in_threadpool(get_all_blacklisted_models)
        data["failure_stats"] = await run_in_threadpool(get_model_failure_stats)
        
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.post("/llm-metrics/reset", dependencies=[Depends(verify_csrf)])
async def llm_metrics_reset():
    """Wipe all LLM metrics, blacklist, and decision quality from the database and Redis."""
    try:
        await run_in_threadpool(reset_llm_metrics)
        await run_in_threadpool(clear_all_blacklisted_models)
        await run_in_threadpool(reset_llm_decision_quality)
        
        # Clear any Redis-based metrics caches if they exist
        redis = get_redis_client()
        await asyncio.to_thread(redis.delete, "llm:metrics:summary", "llm:metrics:timeseries")
        
        # Clear Redis blacklist and failure tracking keys
        blacklist_keys = await asyncio.to_thread(redis.keys, "llm:blacklist:*")
        fail_count_keys = await asyncio.to_thread(redis.keys, "llm:fail_count:*")
        blacklist_level_keys = await asyncio.to_thread(redis.keys, "llm:blacklist_level:*")
        
        all_keys = blacklist_keys + fail_count_keys + blacklist_level_keys
        if all_keys:
            await asyncio.to_thread(redis.delete, *all_keys)
            
        return {"status": "ok"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.get("/llm-metrics/timeseries")
async def llm_metrics_timeseries(period: str = "hour", from_date: Optional[str] = None, to_date: Optional[str] = None, model_filter: str = "all"):
    """Return aggregated LLM metrics for charting based on period and date range."""
    try:
        return await run_in_threadpool(get_llm_metrics_timeseries, period, from_date, to_date, model_filter)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.get("/llm-decision-quality")
async def llm_decision_quality(period_days: int = 7, model_filter: str = "all"):
    """Return LLM decision quality metrics for the dashboard."""
    try:
        return await run_in_threadpool(get_llm_decision_quality_metrics, period_days, model_filter)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@http_router.get("/decision-cache")
async def decision_cache_metrics(period_days: int = 7):
    """Return snapshot-hash decision-cache hit/miss metrics for the dashboard.

    A cache hit skips a Step-2 LLM call, so it writes no llm_metrics row;
    these counters are the only place the cache's savings are visible.
    """
    try:
        return await run_in_threadpool(get_decision_cache_summary, period_days)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.websocket("/api/v1/ws")
async def websocket_endpoint(websocket: WebSocket):
    # --- WebSocket Rate Limiting ---
    client_ip = websocket.client.host if websocket.client else "unknown"
    now = time.time()
    redis = get_redis_client()
    ws_rate_limit_key = f"ws_rate_limit:{client_ip}"
    rate_limit_requests = settings.WEB_RATE_LIMIT_REQUESTS
    rate_limit_window = settings.WEB_RATE_LIMIT_WINDOW

    try:
        await asyncio.to_thread(redis.zremrangebyscore, ws_rate_limit_key, 0, now - rate_limit_window)
        count = await asyncio.to_thread(redis.zcard, ws_rate_limit_key)
        if count >= rate_limit_requests:
            await websocket.close(code=1008)  # Policy Violation
            return
        request_id = uuid.uuid4().hex
        await asyncio.to_thread(redis.zadd, ws_rate_limit_key, {request_id: now})
        await asyncio.to_thread(redis.expire, ws_rate_limit_key, rate_limit_window)
    except Exception as e:
        # Fail-open if Redis is unavailable
        logger.warning(f"WebSocket rate limiter failed, allowing connection: {e}")

    # Verify session for WebSocket (fail-closed like verify_auth)
    if not _web_auth_bypass_enabled():
        if not _web_auth_configured():
            await websocket.close(code=1008)  # Policy Violation
            return
        token = websocket.cookies.get("session_token")
        if not token:
            await websocket.close(code=1008)  # Policy Violation
            return
        session = await _load_session_token(f"session:{token}")
        if not session:
            await websocket.close(code=1008)
            return

    await websocket.accept()
    logger.info("WebSocket client connected")
    last_sent_str = None
    is_first_iteration = True
    try:
        while True:
            try:
                engine = get_engine()
                redis = get_redis_client()

                # Re-check session token to handle expiration during active connection
                if settings.WEB_USERNAME and settings.WEB_PASSWORD:
                    token = websocket.cookies.get("session_token")
                    if not token:
                        await websocket.close(code=1008)  # Policy Violation
                        break
                    session = await _load_session_token(f"session:{token}")
                    if not session:
                        await websocket.close(code=1008)
                        break

                # --- Cached payload: share across all WebSocket clients ---
                now = time.time()
                global _ws_payload_cache, _ws_payload_cache_time
                if not is_first_iteration and _ws_payload_cache is not None and (now - _ws_payload_cache_time) < 5.0:
                    payload = _ws_payload_cache
                else:
                    market_open = await engine._is_market_open()
                    clock = await engine._market_data_manager.get_clock()
                    market_phase = getattr(clock, "phase", None) if clock else None
                    status = "ACTIVE" if market_open else "INACTIVE"
                    # Build current_symbols with display (parallelized to avoid blocking)
                    async def _build_symbol_entry(entry):
                        entry_copy = dict(entry)
                        entry_copy["display"] = await _get_display_symbol(engine, entry["symbol"], entry.get("timeframe"))
                        return entry_copy

                    current_symbols = await asyncio.gather(
                        *[_build_symbol_entry(entry) for entry in engine.current_symbols]
                    ) if engine.current_symbols else []

                    # Fetch and append ISINs for non-BTP symbols
                    if current_symbols:
                        base_symbols = [entry["symbol"].split("/")[0] for entry in current_symbols]
                        isin_map = await run_in_threadpool(get_isin_map_from_db, base_symbols)
                        for entry in current_symbols:
                            base_sym = entry["symbol"].split("/")[0]
                            if not is_btp_isin(base_sym):
                                entry["isin"] = isin_map.get(base_sym)

                    # --- Fetch batch quotes for position symbols ---
                    pos_symbols = {sym.split("/")[0] for sym in engine.positions.keys()}
                    pos_quotes = {}
                    if pos_symbols:
                        try:
                            pos_quotes = await engine._market_data_manager._get_quotes_async(
                                list(pos_symbols), timeout=15.0
                            )
                        except Exception as e:
                            logger.warning(f"WebSocket batch quote fetch failed for positions: {type(e).__name__}: {e}")

                    # Build positions with display_symbol and P&L (parallelized)
                    async def _build_position_entry(sym, pos):
                        pos_copy = dict(pos)
                        pos_copy["display_symbol"] = await _get_display_symbol(engine, sym, pos.get("timeframe"))
                        base_sym = sym.split("/")[0]
                        ticker = pos_quotes.get(base_sym)
                        current_price = ticker.get("last") if ticker else None
                        pos_copy["current_price"] = current_price
                        if current_price is not None and pos.get("price") and pos.get("amount"):
                            pnl = (current_price - pos["price"]) * pos["amount"]
                            pnl_pct = ((current_price - pos["price"]) / pos["price"]) * 100
                            pos_copy["unrealized_pnl"] = pnl
                            pos_copy["unrealized_pnl_pct"] = pnl_pct
                            pos_copy["position_value"] = pos["amount"] * current_price
                        else:
                            pos_copy["unrealized_pnl"] = None
                            pos_copy["unrealized_pnl_pct"] = None
                            pos_copy["position_value"] = None
                        return sym, pos_copy

                    position_results = await asyncio.gather(
                        *[_build_position_entry(sym, pos) for sym, pos in engine.positions.items()]
                    ) if engine.positions else []
                    positions = dict(position_results)

                    balances = await run_in_threadpool(engine.trader.fetch_balance)
                    
                    # Fetch base currency conversion rates for balances
                    base_currency = engine.base_currency
                    forex_symbols = [f"{cur}{base_currency}=X" for cur in balances if cur != base_currency]
                    base_rates = {}
                    if forex_symbols:
                        try:
                            quotes = await engine._market_data_manager._get_quotes_async(forex_symbols, timeout=15.0)
                            for sym, q in quotes.items():
                                if q and q.get("last"):
                                    cur = sym.replace(f"{base_currency}=X", "")
                                    base_rates[cur] = q["last"]
                        except Exception as e:
                            logger.warning(f"WebSocket {base_currency} rate fetch failed: {type(e).__name__}: {e}")

                    balances_base = {}
                    for cur, amt in balances.items():
                        if cur == base_currency:
                            balances_base[cur] = amt
                        else:
                            rate = base_rates.get(cur)
                            if rate:
                                balances_base[cur] = amt * rate
                            else:
                                balances_base[cur] = None

                    pause_info = await engine.get_pause_status()

                    # Strip large/unserializable fields from queued orders before sending
                    queued_orders_payload = [
                        {k: v for k, v in q.items() if k != "signal"}
                        for q in engine.queued_orders
                    ]

                    try:
                        paused_val = await asyncio.to_thread(redis.get, "trading:paused")
                        is_paused = paused_val == "1"
                    except Exception as e:
                        logger.warning(f"WebSocket: failed to read trading:paused from Redis: {type(e).__name__}: {e}")
                        is_paused = False

                    # Fetch discovered symbols for the dashboard table
                    discovered_symbols = await run_in_threadpool(get_all_discovered_symbols)
                    discovered_symbols_payload = [
                        {
                            "symbol": s.get("symbol"),
                            "name": s.get("name", ""),
                            "isin": s.get("isin"),
                            "manual_isin": s.get("manual_isin"),
                            "asset_type": s.get("asset_type"),
                            "country": s.get("country"),
                            "candle_count": s.get("candle_count", 0)
                        }
                        for s in discovered_symbols
                    ]

                    payload = {
                        "current_symbols": current_symbols,
                        "positions": positions,
                        "balances": balances,
                        "balances_base": balances_base,
                        "base_currency": base_currency,
                        "paused": is_paused,
                        "pause_info": pause_info,
                        "queued_orders": queued_orders_payload,
                        "market_open": market_open,
                        "market_phase": market_phase,
                        "status": status,
                        "redis_available": is_redis_available(),
                        "discovered_symbols": discovered_symbols_payload,
                    }
                    _ws_payload_cache = payload
                    _ws_payload_cache_time = now

                is_first_iteration = False
                payload_str = json.dumps(payload)
                if payload_str != last_sent_str:
                    await websocket.send_text(payload_str)
                    last_sent_str = payload_str
            except HTTPException:
                init_str = json.dumps({"status": "initializing"})
                if init_str != last_sent_str:
                    await websocket.send_text(init_str)
                    last_sent_str = init_str
            except WebSocketDisconnect:
                logger.debug("WebSocket client disconnected")
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}", exc_info=True)
                break
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")

@http_router.post("/simulate/backtest/{symbol:path}", dependencies=[Depends(verify_csrf)])
async def simulate_backtest(symbol: str):
    validated_symbol = _validate_symbol_path(symbol)
    engine = get_engine()
    return await engine.simulate_backtest(validated_symbol)

@http_router.post("/simulate/decision/{symbol:path}", dependencies=[Depends(verify_csrf)])
async def simulate_decision(symbol: str):
    validated_symbol = _validate_symbol_path(symbol)
    engine = get_engine()
    return await engine.simulate_decision(validated_symbol)

app.include_router(public_router)
app.include_router(http_router)
