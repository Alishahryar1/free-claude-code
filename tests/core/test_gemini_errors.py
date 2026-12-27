"""Gemini error envelopes map provider statuses to Google status names."""

import pytest

from free_claude_code.core.gemini import gemini_error_payload


@pytest.mark.parametrize(
    ("status_code", "expected"),
    [
        (400, "INVALID_ARGUMENT"),
        (401, "UNAUTHENTICATED"),
        (403, "PERMISSION_DENIED"),
        (404, "NOT_FOUND"),
        (405, "UNIMPLEMENTED"),
        (413, "RESOURCE_EXHAUSTED"),
        (422, "INVALID_ARGUMENT"),
        (429, "RESOURCE_EXHAUSTED"),
        (451, "PERMISSION_DENIED"),
        (500, "INTERNAL"),
        (501, "UNIMPLEMENTED"),
        (502, "UNAVAILABLE"),
        (503, "UNAVAILABLE"),
        (504, "DEADLINE_EXCEEDED"),
        (529, "UNAVAILABLE"),
        (418, "UNKNOWN"),
    ],
)
def test_gemini_error_payload_maps_status_codes(
    status_code: int, expected: str
) -> None:
    assert gemini_error_payload(status_code, "message") == {
        "error": {"code": status_code, "status": expected, "message": "message"}
    }
