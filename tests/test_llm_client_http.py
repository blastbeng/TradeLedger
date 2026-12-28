"""Transport-level tests for ``src.llm.llm_client`` (issue #32).

Real HTTP/health paths via ``httpx.MockTransport`` with sockets blocked.
"""
import socket

import httpx
import pytest

import src.llm.llm_client as llm_client
from src.config.settings import Settings, settings


@pytest.fixture(autouse=True)
def _no_real_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("real network connection attempted during unit test")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(settings, "LLM_PROXY_URL", None)
    monkeypatch.setattr(settings, "LLM_PROXY_CA_BUNDLE", None)


def _install_transport(monkeypatch, handler):
    """Route every ``httpx.Client`` created by ``llm_client`` to a MockTransport."""
    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def _factory(*args, **kwargs):
        return real_client(transport=transport, timeout=kwargs.get("timeout"))

    monkeypatch.setattr(llm_client.httpx, "Client", _factory)
    return transport


def _patch_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: sleeps.append(seconds))
    return sleeps


def _counts(model):
    calls = llm_client.health_metrics.get_metrics()["llm_calls"].get(model) or {}
    return {"success": calls.get("success", 0), "failure": calls.get("failure", 0)}


def _call(model, **overrides):
    kwargs = dict(
        provider="openai",
        url="http://llm.test/chat/completions",
        headers={"Authorization": "Bearer test-key"},
        payload={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        timeout=5.0,
        system_prompt="sys",
        prompt="hello",
        parse_response_fn=lambda data: {"content": "parsed", "usage": {"total_tokens": 3}},
        max_retries=3,
    )
    kwargs.update(overrides)
    return llm_client._execute_llm_request(**kwargs)


_SETTINGS_DEFAULTS = {
    "LLM_PROVIDER": "openai",
    "LLM_MIND_PROVIDER": "",
    "LLM_ACTUATOR_PROVIDER": "",
    "LLM_WEAK_PROVIDER": "",
    "LLM_SENTIMENT_PROVIDER": "",
    "LLM_FALLBACK_ENABLED": False,
    "LLM_PROMPT_CACHING_ENABLED": False,
    "LLM_TEMPERATURE": 0.1,
    "LLM_TIMEOUT": 5.0,
    "LLM_ACTUATOR_TIMEOUT": 5.0,
    "LLM_PROXY_URL": None,
    "LLM_PROXY_CA_BUNDLE": None,
    "AOL_LLM_PROVIDER": "",
    "AOL_LLM_MODEL": [],
    "AOL_BASE_URL": None,
    "AOL_LLM_API_KEY": None,
}
for _family in ("OPENAI", "OLLAMA"):
    for _role in ("", "_MIND", "_ACTUATOR", "_WEAK", "_SENTIMENT"):
        _SETTINGS_DEFAULTS[f"{_family}{_role}_MODEL"] = []
        _SETTINGS_DEFAULTS[f"{_family}{_role}_BASE_URL"] = None
        _SETTINGS_DEFAULTS[f"{_family}{_role}_API_KEY"] = None


def _reset_llm_settings(monkeypatch, provider, models=None, base_url=None, **overrides):
    """Pin every setting the LLM gateway/provider layer reads (env-independent)."""
    models = models or []
    values = dict(_SETTINGS_DEFAULTS)
    values.update({
        "LLM_PROVIDER": provider,
        "OPENAI_BASE_URL": base_url if provider == "openai" else None,
        "OPENAI_MODEL": models if provider == "openai" else [],
        "OLLAMA_BASE_URL": base_url if provider == "ollama" else None,
        "OLLAMA_MODEL": models if provider == "ollama" else [],
    })
    values.update(overrides)
    for field, value in values.items():
        monkeypatch.setattr(settings, field, value)


def test_settings_defaults_reference_real_settings_fields():
    assert set(_SETTINGS_DEFAULTS) <= set(Settings.model_fields)


@pytest.mark.parametrize(
    "steps,expected_attempts,expected_sleeps,error_match",
    [
        ([("ok",)], 1, [], None),
        ([("status", 429, {"Retry-After": "3"}), ("ok",)], 2, [3], None),
        ([("status", 429, {"Retry-After": "600"}), ("ok",)], 2, [60], None),
        ([("status", 429, {"Retry-After": "Mon, 01 Jan 2027 00:00:00 GMT"}), ("ok",)], 2, [1], None),
        ([("status", 400)], 1, [], "HTTP 400"),
        ([("status", 503)], 3, [1, 2], "503"),
        ([("neterr",)], 3, [1, 2], "connection refused"),
    ],
    ids=["success", "429-retry-after", "429-cap-60s", "429-http-date", "400-fail-fast", "503-exhausted", "network-error"],
)
def test_execute_llm_request_retry_matrix(
    monkeypatch, request, steps, expected_attempts, expected_sleeps, error_match
):
    """Real retry/backoff loop: 429 Retry-After, fail-fast 4xx, exhausted 5xx, network errors."""
    model = request.node.name
    attempts = []
    seen = {}
    sleeps = _patch_sleep(monkeypatch)

    def handler(req):
        attempts.append(req)
        if len(attempts) == 1:
            seen["url"] = str(req.url)
            seen["auth"] = req.headers.get("authorization")
            seen["body"] = req.read()
        step = steps[min(len(attempts) - 1, len(steps) - 1)]
        if step[0] == "neterr":
            raise httpx.ConnectError("connection refused", request=req)
        if step[0] == "status":
            return httpx.Response(step[1], headers=step[2] if len(step) > 2 else {}, text="err")
        return httpx.Response(200, json={})

    _install_transport(monkeypatch, handler)
    before = _counts(model)

    error = None
    result = None
    try:
        result = _call(model, max_retries=3)
    except RuntimeError as exc:
        error = exc

    assert len(attempts) == expected_attempts
    assert sleeps == expected_sleeps
    assert seen["url"] == "http://llm.test/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert model.encode() in seen["body"]
    if error_match is None:
        assert error is None
        assert result["content"] == "parsed"
        assert result["usage"]["total_tokens"] == 3
    else:
        assert error is not None
        assert error_match in str(error)
    assert _counts(model) == {
        "success": before["success"] + (0 if error_match else 1),
        "failure": before["failure"] + expected_attempts - (0 if error_match else 1),
    }


_HEALTH_CASES = [
    pytest.param(
        "openai",
        {
            "OPENAI_BASE_URL": "http://openai.test",
            "OPENAI_MODEL": ["actuator-model"],
            "OPENAI_API_KEY": "test-openai-key",
            "OPENAI_MIND_MODEL": ["mind-model"],
            "OPENAI_MIND_BASE_URL": "http://mind.test/",
            "OPENAI_WEAK_MODEL": ["weak-model"],
        },
        {
            "mind": {"status": "connected", "provider": "openai", "model": "mind-model", "error": None},
            "actuator": {"status": "connected", "provider": "openai", "model": "actuator-model", "error": None},
            "weak": {"status": "connected", "provider": "openai", "model": "weak-model", "error": None},
            "sentiment": {"status": "connected", "provider": "openai", "model": "actuator-model", "error": None},
        },
        None,
        # mind uses its own base URL; actuator, weak and sentiment inherit OPENAI_BASE_URL.
        [
            "http://mind.test/models",
            "http://openai.test/models",
            "http://openai.test/models",
            "http://openai.test/models",
        ],
        id="openai",
    ),
    pytest.param(
        "ollama",
        {
            "OLLAMA_BASE_URL": "http://ollama.test",
            "OLLAMA_MODEL": ["llama3"],
            "AOL_LLM_PROVIDER": "openai",
            "AOL_LLM_MODEL": ["aol-model"],
            "AOL_BASE_URL": "http://aol.test",
        },
        {
            "mind": {"status": "connected", "provider": "ollama", "model": "llama3", "error": None},
            "actuator": {"status": "connected", "provider": "ollama", "model": "llama3", "error": None},
            "weak": {"status": "connected", "provider": "ollama", "model": "llama3", "error": None},
            "sentiment": {"status": "connected", "provider": "ollama", "model": "llama3", "error": None},
        },
        {"status": "connected", "provider": "openai", "model": "aol-model", "error": None},
        [
            "http://ollama.test/api/tags",
            "http://ollama.test/api/tags",
            "http://ollama.test/api/tags",
            "http://ollama.test/api/tags",
            "http://aol.test/models",
        ],
        id="ollama-with-aol",
    ),
]


@pytest.mark.parametrize(
    "provider,overrides,expected_roles,expected_aol,expected_urls", _HEALTH_CASES
)
def test_health_resolves_roles(monkeypatch, provider, overrides, expected_roles, expected_aol, expected_urls):
    _reset_llm_settings(monkeypatch, provider, **overrides)
    requests = []

    def handler(request):
        requests.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json={"data": [], "models": []})

    _install_transport(monkeypatch, handler)
    results = llm_client.check_llm_health()

    for role, expected in expected_roles.items():
        assert results[role] == expected
    if expected_aol is None:
        assert results["aol"]["status"] == "disconnected"
        assert "not configured" in results["aol"]["error"]
    else:
        assert results["aol"] == expected_aol
    assert [url for url, _ in requests] == expected_urls
    if provider == "openai":
        assert all(auth == "Bearer test-openai-key" for _, auth in requests)


@pytest.mark.parametrize(
    "provider,extra,expected_error,expect_http",
    [
        ("openai", {"OPENAI_MODEL": ["actuator-model"]}, "No base URL configured", False),
        (
            "bogus-provider",
            {"OPENAI_MODEL": ["actuator-model"]},
            "Unsupported LLM provider: bogus-provider",
            False,
        ),
        ("openai", {"OPENAI_BASE_URL": "http://dead.test", "OPENAI_MODEL": ["actuator-model"]}, None, True),
    ],
    ids=["missing-base-url", "unsupported-provider", "http-500"],
)
def test_health_failure_modes(monkeypatch, provider, extra, expected_error, expect_http):
    _reset_llm_settings(monkeypatch, provider, **extra)
    calls = []

    def handler(request):
        calls.append(request)
        if expect_http:
            return httpx.Response(500, text="upstream error")
        return httpx.Response(200, json={})

    _install_transport(monkeypatch, handler)

    results = llm_client.check_llm_health()

    for role in ("mind", "actuator", "weak", "sentiment"):
        assert results[role]["status"] == "disconnected"
        assert results[role]["provider"] == provider
        assert results[role]["error"]
        if expected_error is not None:
            assert results[role]["error"] == expected_error
    if expect_http:
        assert calls
    else:
        # Fail closed: missing base URL / unsupported provider never touch HTTP.
        assert calls == []
