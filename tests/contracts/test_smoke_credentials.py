"""Smoke boundaries consume and protect ordered provider credentials."""

import json
import subprocess
from pathlib import Path
from typing import Never

import httpx
import pytest

from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.core.json_types import is_wire_dict
from smoke.lib.config import SmokeConfig, redacted
from smoke.product import test_codex_modes_product_live as codex_smoke


@pytest.mark.parametrize(
    "key",
    sorted(
        {
            descriptor.credential_env
            for descriptor in PROVIDER_CATALOG.values()
            if descriptor.credential_env not in (None, "")
        }
    ),
)
def test_smoke_redaction_expands_every_catalog_credential_collection(key: str) -> None:
    first, second = "private-primary-key", "private-primary-key-with-suffix"
    encoded = json.dumps([first, second])
    message = f"{first}; {second}; {encoded}"
    assert redacted(message, {key: encoded}) == (
        f"<redacted:{key}>; <redacted:{key}>; <redacted:{key}>"
    )


def test_smoke_redaction_masks_decoded_escaped_and_unicode_keys() -> None:
    encoded = json.dumps(['quoted-"secret"-key', "秘密-secret-key"])
    result = redacted(
        'Credentials quoted-"secret"-key and 秘密-secret-key',
        {"OPENAI_API_KEY": encoded},
    )
    assert result == (
        "Credentials <redacted:OPENAI_API_KEY> and <redacted:OPENAI_API_KEY>"
    )


def test_smoke_redaction_preserves_scalar_secret_handling() -> None:
    assert (
        redacted(
            "Bearer scalar-provider-secret, bot scalar-bot-secret",
            {
                "OPENAI_API_KEY": "scalar-provider-secret",
                "TELEGRAM_BOT_TOKEN": "scalar-bot-secret",
            },
        )
        == "Bearer <redacted:OPENAI_API_KEY>, bot <redacted:TELEGRAM_BOT_TOKEN>"
    )


def test_smoke_redaction_does_not_fail_while_reporting_malformed_array_input() -> None:
    malformed = '["unfinished-private-key"'
    assert (
        redacted(f"Failed to parse {malformed}", {"OPENAI_API_KEY": malformed})
        == "Failed to parse <redacted:OPENAI_API_KEY>"
    )


@pytest.mark.parametrize(
    "credential", ["synthetic-first", '["synthetic-first","synthetic-tail"]']
)
def test_live_codex_smoke_exports_first_key_as_subprocess_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, credential: str
) -> None:
    monkeypatch.setenv("FCC_SMOKE_CODEX_FREE_MODEL", "open_router/synthetic/free:free")

    def replace_which(name: object) -> str:
        return str(tmp_path / "bin" / "codex")

    monkeypatch.setattr(codex_smoke.shutil, "which", replace_which)

    def replace_run_captured_text(
        *args: object, **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            ["codex", "--version"], 0, stdout="codex synthetic\n", stderr=""
        )

    monkeypatch.setattr(
        codex_smoke,
        "run_captured_text",
        replace_run_captured_text,
    )
    response = httpx.Response(
        200,
        request=httpx.Request("GET", "https://openrouter.ai/api/v1/models"),
        json={
            "data": [
                {
                    "id": "synthetic/free:free",
                    "pricing": {"prompt": "0", "completion": "0"},
                }
            ]
        },
    )

    def replace_get(*args: object, **kwargs: object) -> httpx.Response:
        return response

    monkeypatch.setattr(codex_smoke.httpx, "get", replace_get)

    class CapturedLaunch(Exception):
        pass

    def capture(command: object, **kwargs: object) -> Never:
        env = kwargs["env"]
        assert is_wire_dict(env)
        assert env["OPENROUTER_API_KEY"] == "synthetic-first"
        assert all(isinstance(value, str) for value in env.values())
        raise CapturedLaunch

    monkeypatch.setattr("smoke.lib.server.subprocess.Popen", capture)
    config = SmokeConfig(
        root=Path.cwd(),
        results_dir=tmp_path / "results",
        live=False,
        interactive=False,
        targets=frozenset(),
        provider_matrix=frozenset(),
        timeout_s=1,
        prompt="unused",
        claude_bin="unused",
        worker_id="test",
        settings=settings_from_env({"OPENROUTER_API_KEY": credential}),
    )
    with pytest.raises(CapturedLaunch):
        codex_smoke.test_codex_modes_free_provider_e2e(config, tmp_path)
