"""Credential evidence must not consume inference or reject ambiguous failures."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Never

import httpx
import pytest

from free_claude_code.config.admin.credentials import CredentialSubmission
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import Settings, env_api_keys
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.providers import credential_validation as validation
from free_claude_code.providers.credential_validation import CredentialCheck
from tests.assertions import cancel_and_assert_cancelled

# Minimal published response shapes, independent of the implementation registry.
CASES: list[tuple[str, str, JsonValue, int | None]] = [
    ("anthropic", "https://api.anthropic.com/v1/models?limit=1", {"data": []}, 401),
    (
        "open_router",
        "https://openrouter.ai/api/v1/key",
        {"data": {"label": "key"}},
        401,
    ),
    ("groq", "https://api.groq.com/openai/v1/models", {"data": []}, 401),
    ("together", "https://api.together.ai/v1/models", [], 401),
    (
        "deepseek",
        "https://api.deepseek.com/user/balance",
        {"is_available": True, "balance_infos": []},
        401,
    ),
    ("xai", "https://api.x.ai/v1/api-key", {"api_key_id": "id"}, 401),
    (
        "siliconflow",
        "https://api.siliconflow.com/v1/user/info",
        {"code": 20000, "status": True, "data": {}},
        401,
    ),
    (
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1",
        {"models": []},
        400,
    ),
    ("nebius", "https://api.tokenfactory.nebius.com/v1/models", {"data": []}, 401),
    ("scaleway", "https://api.scaleway.ai/v1/models", {"data": []}, 401),
    ("opper", "https://api.opper.ai/v3/compat/models", {"data": []}, 401),
    (
        "vercel",
        "https://ai-gateway.vercel.sh/v1/credits",
        {"balance": "0", "total_used": "1"},
        401,
    ),
    ("huggingface", "https://huggingface.co/api/whoami-v2", {"name": "user"}, 401),
    ("cohere", "https://api.cohere.com/v1/models?page_size=1", {"models": []}, 498),
    (
        "wafer",
        "https://api.wafer.ai/v1/usage/me?period=1d&endpoint=pass.wafer.ai",
        {"user_id": "id"},
        401,
    ),
    (
        "kimi",
        "https://api.moonshot.ai/v1/users/me/balance",
        {"data": {"available_balance": 0}},
        401,
    ),
    ("nararoute", "https://router.bynara.id/v1/models", {"data": []}, 401),
    ("experiential", "https://api.experientiallabs.ai/v1/models", {"data": []}, 401),
    ("orcarouter", "https://api.orcarouter.ai/v1/models", {"data": []}, 401),
    (
        "xkiro",
        "https://api.xkiro.com/v1/usage",
        {
            "object": "usage",
            "windows": [],
            "free_tokens": {},
            "plan": None,
            "user": None,
            "wallet": None,
        },
        401,
    ),
    (
        "empiriolabs",
        "https://api.empiriolabs.ai/v1/account/usage?limit=1",
        {
            "object": "account_usage",
            "balance": {"amount": 0, "currency": "USD"},
            "summary": {},
            "spend": {},
            "data": [],
            "has_more": False,
        },
        401,
    ),
    (
        "deepinfra",
        "https://api.deepinfra.com/v1/me",
        {"uid": "id", "email": None},
        None,
    ),
    ("mistral", "https://api.mistral.ai/v1/models", {"data": []}, None),
    ("wandb", "https://api.inference.wandb.ai/v1/models", {"data": []}, None),
    ("minimax", "https://api.minimax.io/v1/models", {"data": []}, None),
    (
        "novita",
        "https://api.novita.ai/openapi/v1/billing/balance/detail",
        {"availableBalance": "0"},
        None,
    ),
    ("cerebras", "https://api.cerebras.ai/v1/models", {"data": []}, None),
    ("sambanova", "https://api.sambanova.ai/v1/models", {"data": []}, None),
    (
        "cheaperinference",
        "https://api.cheaperinference.com/v1/models",
        {"data": []},
        None,
    ),
    (
        "fireworks",
        "https://api.fireworks.ai/v1/accounts?pageSize=1",
        {"accounts": []},
        None,
    ),
]


def _settings(provider_id: str) -> Settings:
    descriptor = PROVIDER_CATALOG[provider_id]
    assert descriptor.credential_env is not None
    return settings_from_env({descriptor.credential_env: "secret-not-a-known-format"})


async def _check_credentials(
    settings: Settings, keys: tuple[str, ...]
) -> tuple[CredentialCheck, ...]:
    submissions = tuple(
        CredentialSubmission(key, env_api_keys(settings, key))
        for key in dict.fromkeys(keys)
        if any(d.credential_env == key for d in PROVIDER_CATALOG.values())
    )
    return await validation.check_credentials(settings, submissions)


def _mock_http(
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
) -> list[httpx.AsyncClient]:
    clients = []
    real_client = httpx.AsyncClient

    def factory(
        *, proxy: str | None, timeout: float, follow_redirects: bool
    ) -> httpx.AsyncClient:
        client = real_client(
            proxy=proxy,
            timeout=timeout,
            follow_redirects=follow_redirects,
            transport=httpx.MockTransport(handler),
        )
        clients.append(client)
        return client

    monkeypatch.setattr(validation.httpx, "AsyncClient", factory)
    return clients


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider_id", "url", "payload", "rejection"), CASES)
async def test_documented_probe_acceptance_and_rejection(
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    url: str,
    payload: JsonValue,
    rejection: int | None,
) -> None:
    requests = []
    status = 200
    body = payload

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.method == "GET"
        assert str(request.url) == url
        assert request.headers["Accept"] == "application/json"
        if provider_id == "gemini":
            assert request.headers["x-goog-api-key"] == "secret-not-a-known-format"
            assert "Authorization" not in request.headers
        else:
            assert (
                request.headers["Authorization"] == "Bearer secret-not-a-known-format"
            )
        if provider_id == "novita":
            assert request.headers["Content-Type"] == "application/json"
        assert "secret-not-a-known-format" not in str(request.url)
        assert request.content == b""
        return httpx.Response(status, json=body)

    clients = _mock_http(monkeypatch, respond)
    key = PROVIDER_CATALOG[provider_id].credential_env
    assert key is not None
    result = await _check_credentials(_settings(provider_id), (key, key))
    assert result[0].status == validation.CredentialStatus.VERIFIED
    assert len(requests) == 1
    assert all(client.is_closed for client in clients)

    status = rejection if rejection is not None else 401
    body = {"error": {"message": "secret-not-a-known-format"}}
    if provider_id == "gemini":
        body = {"error": {"details": [{"reason": "API_KEY_INVALID"}]}}
    if provider_id == "siliconflow":
        body = "Invalid token"  # The documented StringData error body.
    result = await _check_credentials(_settings(provider_id), (key,))
    assert result[0].status == (
        validation.CredentialStatus.REJECTED
        if rejection not in (None, 0)
        else validation.CredentialStatus.UNVERIFIED
    )
    assert "secret-not-a-known-format" not in repr(result)
    assert len(requests) == 2
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "status", "body", "expected"),
    [
        (
            "gemini",
            400,
            {"error": {"message": "Bad request"}},
            validation.CredentialStatus.UNVERIFIED,
        ),
        (
            "gemini",
            403,
            {"error": {"details": [{"reason": "API_KEY_INVALID"}]}},
            validation.CredentialStatus.UNVERIFIED,
        ),
        (
            "siliconflow",
            401,
            {"error": "Invalid token"},
            validation.CredentialStatus.REJECTED,
        ),
    ],
)
async def test_rejection_requires_provider_evidence(
    monkeypatch: pytest.MonkeyPatch,
    provider_id: str,
    status: int,
    body: JsonValue,
    expected: validation.CredentialStatus,
) -> None:
    _ = _mock_http(monkeypatch, lambda _: httpx.Response(status, json=body))
    key = PROVIDER_CATALOG[provider_id].credential_env
    assert key is not None
    result = await _check_credentials(_settings(provider_id), (key,))
    assert result[0].status == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 402, 403, 404, 429, 500, 503])
@pytest.mark.parametrize("provider_id", ["groq", "xkiro", "anthropic"])
async def test_ambiguous_errors_warn_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    caplog: pytest.LogCaptureFixture,
    provider_id: str,
) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json={"error": "secret-not-a-known-format"})

    _ = _mock_http(monkeypatch, respond)
    key = PROVIDER_CATALOG[provider_id].credential_env
    assert key is not None
    result = await _check_credentials(_settings(provider_id), (key,))
    assert result[0].status == validation.CredentialStatus.UNVERIFIED
    assert len(requests) == 1
    assert "secret-not-a-known-format" not in caplog.text
    if provider_id == "anthropic":
        assert "Workspace ID" in result[0].message


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 401, 302])
@pytest.mark.parametrize("provider_id", ["groq", "xkiro", "anthropic"])
async def test_non_api_responses_do_not_verify_or_reject(
    monkeypatch: pytest.MonkeyPatch, status: int, provider_id: str
) -> None:
    def callback(request: object) -> httpx.Response:
        return httpx.Response(
            status,
            text="<html>Sign in</html>",
            headers={"Location": "https://other.invalid/"},
        )

    _ = _mock_http(
        monkeypatch,
        callback,
    )
    key = PROVIDER_CATALOG[provider_id].credential_env
    assert key is not None
    result = await _check_credentials(_settings(provider_id), (key,))
    assert result[0].status == validation.CredentialStatus.UNVERIFIED
    assert "unexpected provider response" in result[0].message


@pytest.mark.asyncio
async def test_unsupported_shared_credentials_never_send_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(request: object) -> Never:
        pytest.fail("Public catalogs must not be used to verify a credential")

    _ = _mock_http(monkeypatch, unexpected)
    supported = {PROVIDER_CATALOG[row[0]].credential_env for row in CASES}
    all_keys = {
        d.credential_env
        for d in PROVIDER_CATALOG.values()
        if d.credential_env not in (None, "")
    }
    keys = tuple(all_keys - supported)
    assert "OPENAI_API_KEY" in keys
    result = await _check_credentials(
        settings_from_env(dict.fromkeys(keys, "unverified-key")), keys
    )
    assert len(result) == len(keys)
    assert all(
        check.status == validation.CredentialStatus.UNVERIFIED for check in result
    )
    nim = next(check for check in result if check.key == "NVIDIA_NIM_API_KEY")
    assert nim.message == "Automatic verification is unavailable for NVIDIA NIM."
    assert "saved" not in nim.message.lower()
    messages = {check.key: check.message for check in result}
    assert messages["OPENCODE_API_KEY"] == (
        "Automatic verification is unavailable for OpenCode Zen and OpenCode Go."
    )
    assert messages["ZAI_API_KEY"] == (
        "Automatic verification is unavailable for Z.ai Coding Plan and Z.ai API."
    )


@pytest.mark.asyncio
async def test_probe_timeout_preserves_finished_rejection_and_closes_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.groq.com":
            return httpx.Response(401, json={"error": "invalid key"})
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    clients = _mock_http(monkeypatch, respond)
    monkeypatch.setattr(validation, "MAX_CONCURRENCY", 1)
    monkeypatch.setattr(validation, "REQUEST_TIMEOUT", 0.1)
    settings = settings_from_env({"GROQ_API_KEY": "key", "OPENROUTER_API_KEY": "key"})
    results = await _check_credentials(settings, ("GROQ_API_KEY", "OPENROUTER_API_KEY"))
    assert [r.status for r in results] == [
        validation.CredentialStatus.REJECTED,
        validation.CredentialStatus.UNVERIFIED,
    ]
    assert len(clients) == 2
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_external_cancellation_propagates_and_closes_clients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()

    async def respond(request: object) -> Never:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    clients = _mock_http(monkeypatch, respond)
    task = asyncio.create_task(_check_credentials(_settings("groq"), ("GROQ_API_KEY",)))
    await started.wait()
    await cancel_and_assert_cancelled(task)
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
async def test_connection_failure_is_safe_and_does_not_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def respond(request: httpx.Request) -> Never:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("secret-not-a-known-format", request=request)

    clients = _mock_http(monkeypatch, respond)
    results = await _check_credentials(_settings("groq"), ("GROQ_API_KEY",))
    assert results[0].status == validation.CredentialStatus.UNVERIFIED
    assert "secret-not-a-known-format" not in repr(results)
    assert calls == 1
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_id", "payload"),
    [
        ("deepseek", {"is_available": False, "balance_infos": []}),
        ("xai", {"api_key_id": "id", "team_blocked": True}),
    ],
)
async def test_recognized_restricted_key_warns_instead_of_rejecting(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, payload: JsonObject
) -> None:
    def callback(request: object) -> httpx.Response:
        return httpx.Response(200, json=payload)

    _ = _mock_http(monkeypatch, callback)
    key = PROVIDER_CATALOG[provider_id].credential_env
    assert key is not None
    result = await _check_credentials(_settings(provider_id), (key,))
    assert result[0].status == validation.CredentialStatus.UNVERIFIED
    assert "recognized" in result[0].message


@pytest.mark.asyncio
async def test_checks_are_concurrent_but_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_wave = asyncio.Event()
    release = asyncio.Event()
    active = 0
    peak = 0
    started = []

    async def check(
        settings: object, key: str, probe: object, credential: object
    ) -> CredentialCheck:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        started.append(key)
        if active == 2:
            first_wave.set()
        await release.wait()
        active -= 1
        return validation.CredentialCheck(
            key, validation.CredentialStatus.VERIFIED, "accepted"
        )

    monkeypatch.setattr(validation, "_check_one", check)
    monkeypatch.setattr(validation, "MAX_CONCURRENCY", 2)
    task = asyncio.create_task(
        _check_credentials(
            settings_from_env(
                {
                    "GROQ_API_KEY": "one",
                    "MISTRAL_API_KEY": "two",
                    "OPENROUTER_API_KEY": "three",
                }
            ),
            ("GROQ_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY"),
        )
    )
    await asyncio.wait_for(first_wave.wait(), 5)
    assert len(started) == 2
    release.set()
    results = await task
    assert len(results) == 3
    assert peak == 2


@pytest.mark.asyncio
async def test_programming_errors_do_not_become_permission_to_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(request: object) -> Never:
        raise RuntimeError("unexpected bug")

    clients = _mock_http(monkeypatch, broken)
    with pytest.raises(ExceptionGroup) as error:
        await _check_credentials(_settings("groq"), ("GROQ_API_KEY",))
    assert isinstance(error.value.exceptions[0], RuntimeError)
    assert all(client.is_closed for client in clients)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"data": []},
        {"object": "usage", "windows": None, "free_tokens": {}},
        {"object": "usage", "windows": [], "free_tokens": None},
    ],
)
async def test_xkiro_unexpected_usage_remains_unverified(
    monkeypatch: pytest.MonkeyPatch, payload: JsonObject
) -> None:
    def callback(request: object) -> httpx.Response:
        return httpx.Response(200, json=payload)

    _ = _mock_http(monkeypatch, callback)
    result = await _check_credentials(_settings("xkiro"), ("XKIRO_API_KEY",))
    assert result[0].status == validation.CredentialStatus.UNVERIFIED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"object": "list", "data": []},
        {"object": "account_usage", "balance": None},
        {"object": "usage", "balance": {"amount": 0}},
    ],
)
async def test_empiriolabs_unexpected_usage_remains_unverified(
    monkeypatch: pytest.MonkeyPatch, payload: JsonObject
) -> None:
    _mock_http(monkeypatch, lambda request: httpx.Response(200, json=payload))
    result = await _check_credentials(
        _settings("empiriolabs"), ("EMPIRIOLABS_API_KEY",)
    )
    assert result[0].status == validation.CredentialStatus.UNVERIFIED


@pytest.mark.asyncio
async def test_anthropic_probe_uses_workspace_and_version_without_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"data": []})

    _ = _mock_http(monkeypatch, respond)
    settings = settings_from_env(
        {
            "ANTHROPIC_API_KEY": "api-key",
            "ANTHROPIC_AUTH_TOKEN": "local-token",
            "ANTHROPIC_WORKSPACE_ID": "wrkspc_test",
        }
    )
    checks = await _check_credentials(settings, ("ANTHROPIC_API_KEY",))
    assert checks[0].status is validation.CredentialStatus.VERIFIED
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "GET" and request.url.params["limit"] == "1"
    assert request.headers["Authorization"] == "Bearer api-key"
    assert request.headers["anthropic-workspace-id"] == "wrkspc_test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert "local-token" not in str(request.headers)
