import pytest
from pydantic import ValidationError

from free_claude_code.config.settings import Settings


@pytest.mark.parametrize(
    "field",
    ["HTTP_READ_TIMEOUT", "HTTP_WRITE_TIMEOUT", "HTTP_CONNECT_TIMEOUT",
     "MESSAGING_RATE_WINDOW"],
)
@pytest.mark.parametrize("value", [0, -1, "nan", "inf", "-inf"])
def test_reject_invalid_runtime_numbers(field, value):
    with pytest.raises(ValidationError) as exc:
        Settings.model_validate({field: value})
    assert any(error["loc"] == (field,) for error in exc.value.errors())


@pytest.mark.parametrize(
    ("alias", "field"),
    [
        ("HTTP_READ_TIMEOUT", "http_read_timeout"),
        ("HTTP_WRITE_TIMEOUT", "http_write_timeout"),
        ("HTTP_CONNECT_TIMEOUT", "http_connect_timeout"),
        ("MESSAGING_RATE_WINDOW", "messaging_rate_window"),
    ],
)
def test_accept_positive_runtime_numbers(alias, field):
    settings = Settings.model_validate({alias: "1.5"})
    assert getattr(settings, field) == 1.5
