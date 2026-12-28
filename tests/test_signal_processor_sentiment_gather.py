"""Regression tests for the sentiment slot of the asyncio.gather block (#22).

Bug: `_gather_and_build_prompt` passed a plain `None` into `asyncio.gather(...)`
when `NEWS_ENABLED` is false (the shipped default):

    engine._get_cached_sentiment(symbol) if settings.NEWS_ENABLED else None

`asyncio.gather` calls `ensure_future` on every argument and raises
`TypeError: An asyncio.Future, a coroutine or an awaitable is required` for a
non-awaitable one, aborting every `process_symbol` run.
"""
import ast
import asyncio
import pathlib
from unittest.mock import AsyncMock, MagicMock

from src.config.settings import settings
from src.trading.components.signal_processor import get_cached_sentiment_or_none

SRC_ROOT = pathlib.Path(__file__).resolve().parent.parent / "src"


async def test_sentiment_slot_is_awaitable_when_news_disabled(monkeypatch):
    monkeypatch.setattr(settings, "NEWS_ENABLED", False)
    engine = MagicMock()
    engine._get_cached_sentiment = AsyncMock(return_value={"avg_compound": 0.42})

    results = await asyncio.gather(
        asyncio.sleep(0, result="ok"),
        get_cached_sentiment_or_none(engine, "IT0005433690"),
    )

    assert results == ["ok", None]
    engine._get_cached_sentiment.assert_not_awaited()


async def test_sentiment_slot_fetches_sentiment_when_news_enabled(monkeypatch):
    monkeypatch.setattr(settings, "NEWS_ENABLED", True)
    engine = MagicMock()
    engine._get_cached_sentiment = AsyncMock(return_value={"avg_compound": 0.42})

    assert await get_cached_sentiment_or_none(engine, "IT0005433690") == {"avg_compound": 0.42}
    engine._get_cached_sentiment.assert_awaited_once_with("IT0005433690")


def test_no_non_awaitable_arguments_passed_to_gather_or_wait():
    """Static guard: gather()/wait() args must never be None or `x if c else None`."""
    offenders = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            if node.func.attr not in ("gather", "wait"):
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and arg.value is None:
                    offenders.append(f"{path}:{arg.lineno}")
                elif (
                    isinstance(arg, ast.IfExp)
                    and isinstance(arg.orelse, ast.Constant)
                    and arg.orelse.value is None
                ):
                    offenders.append(f"{path}:{arg.lineno}")
    assert offenders == []
