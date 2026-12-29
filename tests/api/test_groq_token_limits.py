import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from free_claude_code.core.json_types import JsonObject
from tests.api.support import create_test_app
from tests.providers.groq_support import (
    GROQ_MODEL,
    ITPM_MESSAGE,
    ORIGINAL_MAX,
    groq_error_detail,
    groq_provider,
    groq_status_error,
)
from tests.providers.support import build_chat_provider
from tests.wire_payload import object_payload, response_object, string_payload


@pytest.mark.parametrize(
    ("wire", "stream"), [("messages", False), ("messages", True), ("responses", True)]
)
@pytest.mark.parametrize("quota", ["itpm", "tpm"])
def test_groq_quota_failure_reaches_clients_after_correction(
    wire: str, stream: bool, quota: str
) -> None:
    error = (
        groq_status_error(detail=groq_error_detail(ITPM_MESSAGE))
        if quota == "itpm"
        else groq_status_error()
    )
    create = AsyncMock(side_effect=error)
    payload: JsonObject = {"model": f"groq/{GROQ_MODEL}", "stream": stream}
    if wire == "messages":
        payload.update(
            messages=[{"role": "user", "content": "Hello"}], max_tokens=ORIGINAL_MAX
        )
    else:
        payload.update(input="Hello", max_output_tokens=ORIGINAL_MAX)
    provider, sdk = build_chat_provider(groq_provider)
    try:
        with (
            patch(
                "free_claude_code.api.routes.resolve_provider", return_value=provider
            ),
            patch.object(sdk.chat.completions, "create", create),
            TestClient(create_test_app()) as client,
        ):
            response = client.post(f"/v1/{wire}", json=payload)
        assert response.status_code == 400
        assert response.headers["x-should-retry"] == "false"
        body = response_object(response)["error"]
        assert object_payload(body)["type"] == "invalid_request_error"
        assert "token-rate allowance" in string_payload(object_payload(body)["message"])
        assert (
            "Limit 7000, Requested 23253"
            in string_payload(object_payload(body)["message"])
            if quota == "itpm"
            else "Limit 8000" in string_payload(object_payload(body)["message"])
        )
        assert response.headers["request-id"] in string_payload(
            object_payload(body)["message"]
        )
        assert create.await_count == (1 if quota == "itpm" else 2)
        assert create.await_args_list[0].kwargs["max_completion_tokens"] == ORIGINAL_MAX
        if quota == "tpm":
            assert (
                create.await_args_list[1].kwargs["max_completion_tokens"] < ORIGINAL_MAX
            )
    finally:
        asyncio.run(provider.cleanup())
