"""Isolated browser-test composition for the local Admin UI."""

import asyncio
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import pytest
import uvicorn
from playwright.sync_api import Page, expect

from e2e.artifacts import failure_artifacts_recorder as failure_artifacts_recorder
from e2e.code_support import CodeControl
from e2e.server_shutdown import join_server
from free_claude_code.api.app import create_app
from free_claude_code.api.ports import ApiServices
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.ports import ProviderCall
from free_claude_code.config import env_migrations, paths
from free_claude_code.config.admin.credentials import CredentialSubmission
from free_claude_code.config.env_migrations import recognized_env_keys
from free_claude_code.config.loader import (
    ManagedConfigStore,
    clear_settings_cache,
    get_settings,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.harnesses import (
    claude_desktop_integration,
    claude_integration,
    claude_onboarding,
    codex_integration,
    jetbrains_acp_integration,
    vscode_chat_integration,
)
from free_claude_code.providers.base import BaseProvider, ProviderConfig
from free_claude_code.providers.credential_validation import (
    CredentialCheck,
    CredentialStatus,
)
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.runtime.application import ApplicationRuntime
from free_claude_code.runtime.asgi import RuntimeASGIApp
from free_claude_code.runtime.configuration import ConfigurationService
from free_claude_code.runtime.folder_picker import NativeFolderPicker
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.web_tools_support import StubWebToolsClient


@pytest.fixture(scope="session", autouse=True)
def browser_assertion_timeout() -> None:
    # Windows CI can finish UI hydration just beyond Playwright's five-second default.
    expect.set_options(timeout=10_000)


class _ModelListingProvider(BaseProvider):
    def __init__(
        self,
        model_infos: frozenset[ProviderModelInfo] = frozenset(),
        *,
        error: Exception | None = None,
    ) -> None:
        super().__init__(
            ProviderConfig(
                api_key="browser-test",
                base_url="https://provider.invalid/v1",
                http_read_timeout=1.0,
                http_write_timeout=1.0,
                http_connect_timeout=1.0,
                proxy=None,
                log_raw_sse_events=False,
                log_api_error_tracebacks=False,
            )
        )
        self._model_infos = model_infos
        self._error = error

    def preflight_messages(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        model_info: ProviderModelInfo | None = None,
    ) -> None:
        return None

    def preflight_responses(
        self,
        request: OpenAIResponsesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> None:
        return None

    async def cleanup(self) -> None:
        return None

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        if self._error is not None:
            raise self._error
        return self._model_infos

    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        if False:
            yield StreamOutput(("",))

    async def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        if False:
            yield StreamOutput(("",))


@pytest.fixture
def code_control(tmp_path: Path):
    return CodeControl(tmp_path / "code")


@pytest.fixture
def admin_client_files():
    """Allow integration tests to seed client files before server startup."""


@pytest.fixture
def provider_load_guard(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    attempted: list[str] = []

    def forbidden(provider_id: str, *_args):
        attempted.append(provider_id)
        raise AssertionError(f"Browser fixture loaded real provider: {provider_id}")

    monkeypatch.setattr(
        "free_claude_code.providers.runtime.runtime._load_constructor", forbidden
    )
    yield
    assert attempted == [], f"Browser fixture loaded real providers: {attempted}"


# Ports Chromium refuses with net::ERR_UNSAFE_PORT; an OS-assigned port that
# lands here would make every page.goto fail. Mirrors net/base/port_util.cc.
_CHROMIUM_RESTRICTED_PORTS = frozenset(
    {
        7,
        9,
        11,
        13,
        15,
        17,
        19,
        20,
        21,
        22,
        23,
        25,
        37,
        42,
        43,
        53,
        69,
        77,
        79,
        87,
        95,
        101,
        102,
        103,
        104,
        109,
        110,
        111,
        113,
        115,
        117,
        119,
        123,
        135,
        137,
        139,
        143,
        161,
        179,
        389,
        427,
        465,
        512,
        513,
        514,
        515,
        526,
        530,
        531,
        532,
        540,
        548,
        554,
        556,
        563,
        587,
        601,
        636,
        989,
        990,
        993,
        995,
        1719,
        1720,
        1723,
        2049,
        3659,
        4045,
        4190,
        5060,
        5061,
        6000,
        6566,
        6665,
        6666,
        6667,
        6668,
        6669,
        6697,
        10080,
    }
)


def _bind_browser_loadable_listener() -> socket.socket:
    """Bind an OS-assigned loopback port that Chromium will actually load."""
    for _ in range(64):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        address: tuple[str, int] = listener.getsockname()
        if address[1] not in _CHROMIUM_RESTRICTED_PORTS:
            return listener
        listener.close()
    raise RuntimeError("could not bind a port Chromium allows")


@pytest.fixture
def admin_base_url(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    code_control: CodeControl,
    admin_client_files: object,
    provider_load_guard: object,
) -> Iterator[str]:
    """Serve one fully isolated Admin application on an OS-assigned port."""

    config_dir = tmp_path / ".fcc"
    monkeypatch.setenv("DSH_HOME", str(tmp_path / ".dsh"))
    monkeypatch.delenv("FCC_DSH_DESKTOP_API_KEY", raising=False)
    monkeypatch.setattr(
        jetbrains_acp_integration,
        "config_path",
        lambda: tmp_path / ".jetbrains/acp.json",
    )
    monkeypatch.setattr(
        jetbrains_acp_integration,
        "registry_path",
        lambda: tmp_path / "jetbrains/installed.json",
    )
    monkeypatch.setattr(
        jetbrains_acp_integration, "system_root", lambda: tmp_path / "jetbrains/systems"
    )
    monkeypatch.setattr(
        claude_desktop_integration, "config_root", lambda: tmp_path / "Claude-3p"
    )
    monkeypatch.setattr(claude_desktop_integration, "check_unmanaged", lambda: None)
    monkeypatch.setattr(
        claude_desktop_integration,
        "legacy_windows_root",
        lambda: tmp_path / "LegacyClaude-3p",
    )
    monkeypatch.setattr(
        codex_integration, "config_path", lambda: tmp_path / ".codex" / "config.toml"
    )
    monkeypatch.setattr(
        vscode_chat_integration,
        "config_path",
        lambda: tmp_path / "vscode/chatLanguageModels.json",
    )
    monkeypatch.setattr(
        claude_onboarding, "state_path", lambda: tmp_path / ".claude.json"
    )
    monkeypatch.setattr(
        claude_integration,
        "settings_path",
        lambda: tmp_path / "vscode" / "settings.json",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for key in recognized_env_keys():
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("FCC_ENV_FILE", raising=False)
    monkeypatch.setenv("MODEL", "open_router/e2e-default")
    monkeypatch.setenv("OPENROUTER_API_KEY", "e2e-openrouter-key")
    monkeypatch.setenv("GROQ_API_KEY", "e2e-groq-key")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "e2e-cloudflare-token")
    monkeypatch.setenv("MESSAGING_PLATFORM", "none")
    monkeypatch.setenv("VOICE_NOTE_ENABLED", "false")
    monkeypatch.setenv("FCC_OPEN_BROWSER", "false")
    monkeypatch.setenv("PROXY_AUTH_ENABLED", "false")
    overrides: dict[str, str] = getattr(request, "param", {})
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(paths, "config_dir_path", lambda: config_dir)
    monkeypatch.setattr(env_migrations, "legacy_env_paths", lambda: ())
    monkeypatch.setattr(env_migrations, "verified_checkout_env_path", lambda: None)
    clear_settings_cache()

    async def verified_credentials(
        settings: object, submissions: Sequence[CredentialSubmission]
    ):
        return tuple(
            CredentialCheck(
                submission.key,
                CredentialStatus.VERIFIED,
                "API key accepted.",
                index,
                submission.provider_id,
            )
            for submission in submissions
            for index, _ in enumerate(submission.credentials)
        )

    monkeypatch.setattr(
        "free_claude_code.runtime.application.check_credentials", verified_credentials
    )

    store = ManagedConfigStore()
    store.initialize({})
    store.commit(
        dict(store.read({}).managed) | {"ANTHROPIC_AUTH_TOKEN": "e2e-proxy-token"}
    )

    provider_secret = "CREDENTIAL[unrecognized-format-987654321]"
    providers: dict[str, BaseProvider] = {
        **{
            name: _ModelListingProvider(
                error=ConnectionError("Local fixture is offline")
            )
            for name in ("lmstudio", "llamacpp", "ollama")
        },
        "nvidia_nim": _ModelListingProvider(),
        "open_router": _ModelListingProvider(
            frozenset(
                {
                    ProviderModelInfo("vendor/model-a"),
                    ProviderModelInfo(
                        "vendor/model-b",
                        supports_thinking=True,
                        context_window_tokens=100_000,
                        max_output_tokens=20_000,
                    ),
                    ProviderModelInfo(
                        "vendor/small-context",
                        supports_thinking=True,
                        context_window_tokens=8_192,
                        max_output_tokens=4_096,
                    ),
                }
            )
        ),
        "groq": _ModelListingProvider(
            error=RuntimeError(f"Provider rejected credential {provider_secret}")
        ),
    }

    async def fixture_provider(
        provider_id: str,
        _settings: Settings,
        _admission_registry,
        _api_key_number,
        _history_cache=None,
    ) -> BaseProvider:
        if provider_id not in providers:
            raise AssertionError(f"Missing browser fixture provider: {provider_id}")
        return providers[provider_id]

    manager = ProviderRuntimeManager(
        get_settings(),
        runtime_factory=lambda snapshot, admission_registry, history_cache=None: (
            ProviderRuntime(
                snapshot,
                admission_registry,
                None,
                {
                    (provider_id, 1): provider
                    for provider_id, provider in providers.items()
                },
                provider_constructor=fixture_provider,
            )
        ),
    )
    runtime = ApplicationRuntime(
        manager,
        configuration=ConfigurationService(ManagedConfigStore()),
        transcriber=None,
        code_service=code_control.service,
        database=code_control.database,
    )

    async def pick_folder(
        picker: NativeFolderPicker, initial: str | None, stop: asyncio.Event
    ) -> str | None:
        return await code_control.folder_picker.select(initial, stop)

    monkeypatch.setattr(
        NativeFolderPicker,
        "_select",
        pick_folder,
    )
    app = RuntimeASGIApp(
        create_app(
            ApiServices(
                requests=manager,
                admin=runtime,
                integrations=runtime.integrations,
                tasks=runtime,
                web_tools=StubWebToolsClient(),
                code=code_control.service,
            )
        ),
        runtime,
    )

    async def local_provider_result(
        provider_id: str,
        base_url: str,
        path: str,
    ) -> dict[str, object]:
        return {
            "provider_id": provider_id,
            "status": "reachable",
            "label": "Reachable",
            "base_url": base_url,
        }

    monkeypatch.setattr(
        "free_claude_code.api.admin_routes._check_local_provider",
        local_provider_result,
    )

    listener = _bind_browser_loadable_listener()
    listener.listen(128)
    address: tuple[str, int] = listener.getsockname()
    port = address[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            log_level="error",
            access_log=False,
            lifespan="on",
        )
    )

    async def serve() -> None:
        code_control.loop = asyncio.get_running_loop()
        await server.serve(sockets=[listener])

    def run_server() -> None:
        if sys.platform == "win32":
            # This HTTP-only fixture owns no subprocess transports. A browser
            # reset can interrupt Proactor socket cleanup on Python 3.14.0;
            # use the selector loop here, leaving Playwright's loop unchanged.
            asyncio.run(
                serve(),
                loop_factory=asyncio.SelectorEventLoop,
            )
        else:
            asyncio.run(serve())

    thread = threading.Thread(
        target=run_server,
        name="fcc-admin-playwright",
        daemon=True,
    )
    thread.start()

    # Each xdist worker's first start is cold (imports, disk cache), and busy
    # macOS runners have taken over 5s; the limit only catches a hung startup.
    deadline = time.monotonic() + 30.0
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Admin browser-test server exited during startup")
            if time.monotonic() >= deadline:
                raise TimeoutError("Admin browser-test server did not start")
            time.sleep(0.01)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        join_server(thread, code_control, request)
        listener.close()
        clear_settings_cache()


@pytest.fixture(autouse=True)
def close_browser_connections_before_server_teardown(
    admin_base_url: str,
    page: Page,
) -> Iterator[None]:
    del admin_base_url
    yield
    if not page.is_closed():
        page.goto("about:blank")
        # Context disposal can otherwise leak an unfinished route.fetch() error
        # into the next test's Playwright call.
        page.unroute_all(behavior="ignoreErrors")
