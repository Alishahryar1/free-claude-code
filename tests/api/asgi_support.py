"""ASGI request scopes and response capture for stream tests."""

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Scope, Send

from free_claude_code.api.response_streams import terminal_execution_error_response
from free_claude_code.core.anthropic import anthropic_failure_payload
from free_claude_code.core.failures import ExecutionFailure


def http_scope(
    path: str = "/v1/messages",
    *,
    method: str = "POST",
) -> Scope:
    return {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [],
        "client": None,
        "server": None,
    }


def json_error(exc: BaseException) -> JSONResponse:
    if isinstance(exc, ExecutionFailure):
        return terminal_execution_error_response(
            status_code=exc.status_code,
            content=anthropic_failure_payload(exc),
        )
    return JSONResponse(
        status_code=500,
        content={
            "type": "error",
            "error": {"type": "api_error", "message": "failed"},
        },
    )


async def serve_response(
    response: ASGIApp,
    *,
    path: str = "/v1/messages",
    send: Send | None = None,
) -> list[Message]:
    messages: list[Message] = []

    async def receive() -> Message:
        raise AssertionError("ASGI spec 2.4 responses must not read receive")

    async def collect(message: Message) -> None:
        messages.append(message)

    await response(http_scope(path), receive, send if send is not None else collect)
    return messages
