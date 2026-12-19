"""Substitute HTTP responses underneath the real provider clients."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Unpack

import httpx
import httpx2
import pytest
from typing_extensions import TypedDict

from free_claude_code.core.json_types import JsonObject


class _NativeClientOptions(TypedDict, total=False, closed=True):
    timeout: httpx.Timeout
    follow_redirects: bool
    event_hooks: Mapping[str, list[Callable[[httpx.Request], Awaitable[None]]]]


class _SDKClientOptions(TypedDict, total=False, closed=True):
    timeout: httpx2.Timeout | float | None
    follow_redirects: bool
    limits: httpx2.Limits


def mock_provider_http(
    monkeypatch: pytest.MonkeyPatch,
    payload: Callable[[httpx.Request | httpx2.Request], tuple[int, JsonObject | bytes]],
) -> None:
    def response[T: (httpx.Response, httpx2.Response)](
        request: httpx.Request | httpx2.Request, response_type: type[T]
    ) -> T:
        status, value = payload(request)
        if isinstance(value, dict):
            return response_type(status, json=value)
        return response_type(
            status, headers={"content-type": "text/event-stream"}, content=value
        )

    native_transport = httpx.MockTransport(
        lambda request: response(request, httpx.Response)
    )
    sdk_transport = httpx2.MockTransport(
        lambda request: response(request, httpx2.Response)
    )

    native_init = httpx.AsyncClient.__init__
    sdk_init = httpx2.AsyncClient.__init__

    # Inject the mocks before the clients can load TLS settings or mount proxies.
    def init_native_client(
        client: httpx.AsyncClient,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        proxy: str | httpx.URL | httpx.Proxy | None = None,
        **options: Unpack[_NativeClientOptions],
    ) -> None:
        native_init(client, transport=native_transport, **options)

    def init_sdk_client(
        client: httpx2.AsyncClient,
        *,
        transport: httpx2.AsyncBaseTransport | None = None,
        proxy: str | httpx2.URL | httpx2.Proxy | None = None,
        **options: Unpack[_SDKClientOptions],
    ) -> None:
        sdk_init(client, transport=sdk_transport, **options)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init_native_client)
    monkeypatch.setattr(httpx2.AsyncClient, "__init__", init_sdk_client)
