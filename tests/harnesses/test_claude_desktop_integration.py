import json
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from free_claude_code.config.paths import claude_desktop_disconnect_path
from free_claude_code.core.gateway_model_ids import desktop_model_id
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.harnesses import claude_desktop_integration as desktop
from free_claude_code.harnesses.claude_desktop_integration import (
    check_unmanaged,
    config_root,
)
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
)

URL = "http://127.0.0.1:8000"
TOKEN = "desktop-test-token"


def test_connect_preserves_pending_windows_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "Local/Claude-3p"
    legacy = tmp_path / "Roaming/Claude-3p"
    record = claude_desktop_disconnect_path()
    monkeypatch.setattr(desktop.sys, "platform", "win32")
    monkeypatch.setattr(desktop, "legacy_windows_root", lambda: legacy)
    other = "11111111-1111-4111-8111-111111111111"
    write(legacy / "configLibrary" / f"{other}.json", {"user": "settings"})
    write(
        meta(legacy), {"appliedId": other, "entries": [{"id": other, "name": "Other"}]}
    )
    write(legacy / "claude-code-sessions/history.json", {"chat": "keep"})
    before = {p.relative_to(legacy): p.read_bytes() for p in legacy.rglob("*.json")}
    assert (
        desktop.configure(root, URL, TOKEN, disconnect_path=record)["connected"]
        is False
    )
    assert not desktop.refresh_connected(root, URL, TOKEN, disconnect_path=record)
    with pytest.raises(desktop.PendingMigrationError):
        _ = desktop.configure(root, URL, TOKEN, True, disconnect_path=record)
    assert not root.exists()
    assert not record.exists()
    assert {
        p.relative_to(legacy): p.read_bytes() for p in legacy.rglob("*.json")
    } == before
    # Simulate Desktop completing its own native migration, then retry Connect.
    root.parent.mkdir(parents=True)
    _ = legacy.rename(root)
    assert (
        desktop.configure(root, URL, TOKEN, True, disconnect_path=record)["connected"]
        is True
    )
    assert (root / "configLibrary" / f"{other}.json").read_bytes() == before[
        Path("configLibrary") / f"{other}.json"
    ]
    assert (root / "claude-code-sessions/history.json").read_bytes() == before[
        Path("claude-code-sessions/history.json")
    ]


@pytest.mark.parametrize(
    "platform,existing_root,existing_legacy",
    [("win32", False, False), ("win32", True, True), ("darwin", False, True)],
)
def test_connect_allowed_without_pending_migration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    existing_root: bool,
    existing_legacy: bool,
) -> None:
    root = tmp_path / "current"
    legacy = tmp_path / "legacy"
    monkeypatch.setattr(desktop.sys, "platform", platform)
    monkeypatch.setattr(desktop, "legacy_windows_root", lambda: legacy)
    if existing_root:
        root.mkdir()
    if existing_legacy:
        write(legacy / "history.json", {"chat": "keep"})
    assert (
        desktop.configure(
            root, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is True
    )
    if existing_legacy:
        assert read(legacy / "history.json") == {"chat": "keep"}


@pytest.mark.parametrize(
    "platform,variable,suffix",
    [
        ("win32", "LOCALAPPDATA", "local/Claude-3p"),
        ("darwin", None, "Library/Application Support/Claude-3p"),
        ("linux", "XDG_CONFIG_HOME", "local/Claude-3p"),
    ],
)
def test_platform_config_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    platform: str,
    variable: str | None,
    suffix: str,
) -> None:
    monkeypatch.setattr(desktop.sys, "platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    if variable not in (None, ""):
        monkeypatch.setenv(variable, str(tmp_path / "local"))
    assert config_root() == tmp_path / suffix


@pytest.mark.parametrize("state", ["absent", "empty", "policy", "unreadable"])
def test_windows_policy_boundary(monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    opened: list[tuple[int, str]] = []

    def open_key(hive: int, path: str) -> nullcontext[str]:
        opened.append((hive, path))
        if state == "absent":
            raise FileNotFoundError
        if state == "unreadable":
            raise PermissionError
        return nullcontext("test-key")

    monkeypatch.setattr(desktop.sys, "platform", "win32")

    def callback(key: object) -> tuple[int, int, int]:
        return (0, int(state == "policy"), 0)

    monkeypatch.setitem(
        desktop.sys.modules,
        "winreg",
        SimpleNamespace(
            HKEY_LOCAL_MACHINE=1,
            HKEY_CURRENT_USER=2,
            OpenKey=open_key,
            QueryInfoKey=callback,
        ),
    )
    if state in {"policy", "unreadable"}:
        with pytest.raises(desktop.ManagedDesktopError):
            check_unmanaged()
    else:
        check_unmanaged()
        assert opened == [
            (1, r"SOFTWARE\Policies\Claude"),
            (2, r"SOFTWARE\Policies\Claude"),
        ]


def read(path: Path) -> JsonObject:
    return decode_object(path.read_text())


def write(path: Path, value: JsonValue) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(json.dumps(value))


def profile(root: Path) -> Path:
    return root / "configLibrary" / f"{desktop.FCC_ID}.json"


def meta(root: Path) -> Path:
    return root / "configLibrary" / "_meta.json"


def mode(root: Path) -> Path:
    return root / "claude_desktop_config.json"


def token_record() -> Path:
    return claude_desktop_disconnect_path().with_name("claude-desktop-token.json")


def seal(root: Path) -> None:
    """Replace the stored key the way Claude Desktop encrypts it in place."""
    config = read(profile(root))
    config["inferenceGatewayApiKey"] = "__sealed__:v1:opaque"
    write(profile(root), config)


def test_fresh_connection_and_disconnect_preserve_native_library(
    tmp_path: Path,
) -> None:
    root = tmp_path / "desktop"
    assert (
        desktop.configure(
            root, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is False
    )
    assert not root.exists()
    assert (
        desktop.refresh_connected(
            root, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
        )
        is False
    )
    assert not root.exists()
    assert (
        desktop.configure(
            root, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is True
    )
    assert read(meta(root))["appliedId"] == desktop.FCC_ID
    assert read(mode(root))["deploymentMode"] == "3p"
    assert read(profile(root))["inferenceGatewayApiKey"] == TOKEN
    assert read(profile(root))["modelDiscoveryEnabled"] is True
    assert "inferenceModels" not in read(profile(root))
    assert read(profile(root))["coworkEgressAllowedHosts"] == ["*"]
    before = {p: p.read_bytes() for p in root.rglob("*.json")}
    assert (
        desktop.refresh_connected(
            root, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
        )
        is False
    )
    desktop.configure(
        root, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    assert {p: p.read_bytes() for p in root.rglob("*.json")} == before
    assert (
        desktop.configure(
            root, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is False
    )
    assert not profile(root).exists()
    assert read(mode(root))["deploymentMode"] == "1p"
    assert read(meta(root))["entries"] == [
        {"id": desktop.DEFAULT_ID, "name": "Default"}
    ]
    assert read(root / "configLibrary" / f"{desktop.DEFAULT_ID}.json") == {}
    after = {p: p.read_bytes() for p in root.rglob("*.json")}
    desktop.configure(
        root, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
    )
    assert {p: p.read_bytes() for p in root.rglob("*.json")} == after


@pytest.mark.parametrize("reconnect", [False, True])
@pytest.mark.parametrize(
    "egress",
    [
        {},
        {"coworkEgressAllowedHosts": []},
        {"coworkEgressAllowedHosts": ["github.com"]},
    ],
)
def test_connection_defaults_missing_egress_and_preserves_explicit_policy(
    tmp_path: Path, reconnect: bool, egress: JsonObject
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    config = read(profile(tmp_path))
    _ = config.pop("coworkEgressAllowedHosts", None)
    config.update(egress)
    write(profile(tmp_path), config)
    before = profile(tmp_path).read_bytes()
    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is True
    )
    assert profile(tmp_path).read_bytes() == before

    if reconnect:
        desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    else:
        assert desktop.refresh_connected(
            tmp_path, URL, TOKEN, disconnect_path=record
        ) is (len(egress) == 0)

    assert read(profile(tmp_path))["coworkEgressAllowedHosts"] == egress.get(
        "coworkEgressAllowedHosts", ["*"]
    )
    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is True
    )
    assert not desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)


@pytest.mark.parametrize("reconnect", [False, True])
@pytest.mark.parametrize(
    "models",
    [
        [desktop_model_id("nvidia_nim/one"), desktop_model_id("nvidia_nim/two")],
        [
            {
                "name": desktop_model_id("nvidia_nim/two"),
                "labelOverride": "Preferred model",
                "maxEffort": "high",
            },
            {"name": desktop_model_id("nvidia_nim/one")},
        ],
    ],
)
def test_model_override_survives_refresh_and_connect(
    tmp_path: Path, reconnect: bool, models: JsonValue
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    config = read(profile(tmp_path))
    config["inferenceModels"] = models
    write(profile(tmp_path), config)
    before = profile(tmp_path).read_bytes(), profile(tmp_path).stat().st_mtime_ns

    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is True
    )
    if reconnect:
        assert (
            desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)[
                "connected"
            ]
            is True
        )
    else:
        assert not desktop.refresh_connected(
            tmp_path, URL, TOKEN, disconnect_path=record
        )

    assert read(profile(tmp_path))["inferenceModels"] == models
    assert (
        profile(tmp_path).read_bytes(),
        profile(tmp_path).stat().st_mtime_ns,
    ) == before
    del config["inferenceModels"]
    write(profile(tmp_path), config)
    assert not desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)
    assert "inferenceModels" not in read(profile(tmp_path))


def test_refresh_rotates_credentials_without_reactivating(tmp_path: Path) -> None:
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    config = read(profile(tmp_path))
    models = [
        {"name": desktop_model_id("nvidia_nim/two"), "labelOverride": "Preferred"},
        {"name": desktop_model_id("nvidia_nim/one"), "maxEffort": "high"},
    ]
    config["inferenceModels"] = models
    write(profile(tmp_path), config)
    assert desktop.refresh_connected(
        tmp_path,
        "http://localhost:9000",
        "new-token",
        disconnect_path=claude_desktop_disconnect_path(),
    )
    refreshed = read(profile(tmp_path))
    assert refreshed["inferenceModels"] == models
    assert refreshed["inferenceGatewayBaseUrl"] == "http://localhost:9000"
    assert refreshed["inferenceGatewayApiKey"] == "new-token"
    assert (
        desktop.configure(
            tmp_path,
            "http://localhost:9000",
            "new-token",
            disconnect_path=claude_desktop_disconnect_path(),
        )["connected"]
        is True
    )
    write(mode(tmp_path), {"deploymentMode": "1p", "unrelated": True})
    before = profile(tmp_path).read_bytes()
    assert not desktop.refresh_connected(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    assert profile(tmp_path).read_bytes() == before
    assert read(mode(tmp_path))["unrelated"] is True


def test_refresh_repairs_registered_profile_header_without_changing_selection(
    tmp_path: Path,
) -> None:
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    config = read(profile(tmp_path))
    config["inferenceCustomHeaders"] = {"X-Other": "preserved"}
    write(profile(tmp_path), config)
    metadata = meta(tmp_path).read_bytes()
    assert (
        desktop.configure(
            tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is False
    )
    assert desktop.refresh_connected(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    assert (
        desktop.configure(
            tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is True
    )
    assert meta(tmp_path).read_bytes() == metadata
    assert read(profile(tmp_path))["inferenceCustomHeaders"] == {
        "X-Other": "preserved",
        "X-FCC-Model-View": "claude-desktop",
    }


@pytest.mark.parametrize(
    "failure",
    ["intent", "default", "selection", "mode", "profile", "metadata", "record"],
)
def test_disconnect_recovers_every_failure_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    write(
        meta(tmp_path),
        {
            "appliedId": desktop.FCC_ID,
            "entries": [{"id": desktop.FCC_ID, "name": "FCC"}],
        },
    )
    default = tmp_path / "configLibrary" / f"{desktop.DEFAULT_ID}.json"
    default.unlink()
    atomic, unlink = desktop.atomic_write_text, Path.unlink

    def fail_write(path: Path, content: str) -> None:
        value = decode_object(content)
        step = (
            "intent"
            if path == record
            else "default"
            if path == default
            else "mode"
            if path == mode(tmp_path)
            else "selection"
            if any(
                object_payload(e)["id"] == desktop.FCC_ID
                for e in array_payload(value.get("entries", []))
            )
            else "metadata"
        )
        if step == failure:
            raise PermissionError("test")
        atomic(path, content)

    def fail_unlink(path: Path, missing_ok: bool = False) -> None:
        if (failure == "profile" and path == profile(tmp_path)) or (
            failure == "record" and path == record
        ):
            raise PermissionError("test")
        return unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(desktop, "atomic_write_text", fail_write)
        patch.setattr(Path, "unlink", fail_unlink)
        with pytest.raises(PermissionError):
            _ = desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
        selected = read(meta(tmp_path))["appliedId"]
        assert (tmp_path / "configLibrary" / f"{selected}.json").exists()
        status = desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)
        assert status["disconnect_pending"] is (failure != "intent")
        assert TOKEN not in json.dumps(status)
        before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
        if record.exists():
            assert not desktop.refresh_connected(
                tmp_path, URL, "rotated-token", disconnect_path=record
            )
        assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before
        if record.exists():
            with pytest.raises(desktop.PendingDisconnectError):
                _ = desktop.configure(
                    tmp_path, URL, TOKEN, True, disconnect_path=record
                )
    result = desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    assert result["connected"] is False
    assert result["disconnect_pending"] is False
    assert not profile(tmp_path).exists()
    assert not record.exists()
    assert read(meta(tmp_path))["appliedId"] == desktop.DEFAULT_ID
    assert read(mode(tmp_path))["deploymentMode"] == "1p"
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before


def test_other_profiles_and_unknown_settings_are_preserved(tmp_path: Path) -> None:
    other = "11111111-1111-4111-8111-111111111111"
    other_path = tmp_path / "configLibrary" / f"{other}.json"
    write(other_path, {"inferenceProvider": "gateway", "secret": "other-secret"})
    write(
        meta(tmp_path),
        {"entries": [{"id": other, "name": "Other"}], "appliedId": other, "extra": 1},
    )
    write(mode(tmp_path), {"deploymentMode": "3p", "keep": "yes"})
    before = other_path.read_bytes()
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    config = read(profile(tmp_path))
    config["keep"] = True
    object_payload(config["inferenceCustomHeaders"])["X-Other"] = "value"
    config["inferenceModels"] = ["old-model"]
    write(profile(tmp_path), config)
    desktop.refresh_connected(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    assert read(profile(tmp_path))["keep"] is True
    headers = object_payload(read(profile(tmp_path))["inferenceCustomHeaders"])
    assert headers["X-Other"] == "value"
    assert read(profile(tmp_path))["inferenceModels"] == config["inferenceModels"]
    metadata = read(meta(tmp_path))
    metadata["appliedId"] = other
    metadata["hybridPointer"] = {"bootstrapUrl": "https://example.test"}
    write(meta(tmp_path), metadata)
    assert not desktop.refresh_connected(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    desktop.configure(
        tmp_path, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
    )
    assert read(meta(tmp_path))["appliedId"] == other
    assert "hybridPointer" in read(meta(tmp_path))
    assert read(meta(tmp_path))["extra"] == 1
    assert read(mode(tmp_path)) == {"deploymentMode": "3p", "keep": "yes"}
    assert other_path.read_bytes() == before


def callback(root: Path) -> Path:
    return root / "configLibrary" / f"{desktop.DEFAULT_ID}.json"


def callback_2(root: object) -> Path:
    return token_record()


@pytest.mark.parametrize(
    "failed_write",
    [
        callback,
        profile,
        callback_2,
        meta,
        mode,
    ],
    ids=["default", "profile", "fingerprint", "meta", "mode"],
)
def test_connect_partial_write_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failed_write: Callable[[Path], Path],
) -> None:
    atomic = desktop.atomic_write_text
    failed = failed_write(tmp_path)

    def fail(path: Path, content: str) -> None:
        if path == failed:
            raise PermissionError("test")
        atomic(path, content)

    monkeypatch.setattr(desktop, "atomic_write_text", fail)
    with pytest.raises(PermissionError):
        _ = desktop.configure(
            tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )
    assert not mode(tmp_path).exists()
    monkeypatch.setattr(desktop, "atomic_write_text", atomic)
    assert (
        desktop.configure(
            tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )["connected"]
        is True
    )


@pytest.mark.parametrize("missing_header", [False, True])
def test_disconnect_recovers_orphan_after_delete_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_header: bool
) -> None:
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    if missing_header:
        config = read(profile(tmp_path))
        del config["inferenceCustomHeaders"]
        write(profile(tmp_path), config)
    unlink = Path.unlink

    def fail(path: Path, missing_ok: bool = False) -> None:
        if path == profile(tmp_path):
            raise PermissionError("test")
        return unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail)
    with pytest.raises(PermissionError):
        _ = desktop.configure(
            tmp_path,
            URL,
            TOKEN,
            False,
            disconnect_path=claude_desktop_disconnect_path(),
        )
    assert read(mode(tmp_path))["deploymentMode"] == "1p"
    assert read(meta(tmp_path))["appliedId"] != desktop.FCC_ID
    monkeypatch.setattr(Path, "unlink", unlink)
    desktop.configure(
        tmp_path, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
    )
    assert not profile(tmp_path).exists()


def test_disconnect_last_entry_creates_default(tmp_path: Path) -> None:
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    write(
        meta(tmp_path),
        {
            "appliedId": desktop.FCC_ID,
            "entries": [{"id": desktop.FCC_ID, "name": "FCC"}],
        },
    )
    (tmp_path / "configLibrary" / f"{desktop.DEFAULT_ID}.json").unlink()
    status = desktop.configure(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    paths = status["paths"]
    assert isinstance(paths, dict)
    assert "default_profile" in paths
    desktop.configure(
        tmp_path, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
    )
    assert read(meta(tmp_path))["appliedId"] == desktop.DEFAULT_ID


@pytest.mark.parametrize(
    "metadata",
    [
        [],
        {},
        {"entries": []},
        {"entries": [{"id": desktop.FCC_ID, "name": "FCC"}], "appliedId": []},
        {"entries": [{"id": desktop.FCC_ID, "name": "FCC"}], "appliedId": {}},
        {
            "entries": [{"id": "../../other", "name": "Other"}],
            "appliedId": "../../other",
        },
    ],
)
def test_invalid_metadata_is_never_overwritten(
    tmp_path: Path, metadata: JsonValue
) -> None:
    write(meta(tmp_path), metadata)
    before = meta(tmp_path).read_bytes()
    with pytest.raises(ValueError):
        _ = desktop.configure(
            tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )
    assert meta(tmp_path).read_bytes() == before
    assert not profile(tmp_path).exists()


def test_reserved_profile_collision_is_not_overwritten(tmp_path: Path) -> None:
    write(profile(tmp_path), {"inferenceProvider": "bedrock"})
    with pytest.raises(ValueError):
        _ = desktop.configure(
            tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
        )
    assert read(profile(tmp_path)) == {"inferenceProvider": "bedrock"}


@pytest.mark.parametrize("url,token", [("http://192.0.2.1:8000", TOKEN), (URL, "")])
def test_invalid_gateway_does_not_write(tmp_path: Path, url: str, token: str) -> None:
    with pytest.raises(ValueError):
        _ = desktop.configure(
            tmp_path, url, token, True, disconnect_path=claude_desktop_disconnect_path()
        )
    assert list(tmp_path.rglob("*.json")) == []


def test_disconnect_selects_empty_profile_not_other_forced_gateway(
    tmp_path: Path,
) -> None:
    other = "11111111-1111-4111-8111-111111111111"
    other_path = tmp_path / "configLibrary" / f"{other}.json"
    write(
        other_path,
        {"inferenceProvider": "gateway", "disableDeploymentModeChooser": True},
    )
    write(
        meta(tmp_path),
        {"entries": [{"id": other, "name": "Other"}], "appliedId": other},
    )
    before = other_path.read_bytes()
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    desktop.configure(
        tmp_path, URL, TOKEN, False, disconnect_path=claude_desktop_disconnect_path()
    )
    selected = read(meta(tmp_path))["appliedId"]
    # Native Desktop gives a selected provider's disabled chooser priority over 1p.
    assert read(tmp_path / "configLibrary" / f"{selected}.json") == {}
    assert other_path.read_bytes() == before


def test_unlink_failure_remains_retryable_after_status_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    desktop.configure(
        tmp_path, URL, TOKEN, True, disconnect_path=claude_desktop_disconnect_path()
    )
    unlink = Path.unlink

    def fail(path: Path, missing_ok: bool = False) -> None:
        if path == profile(tmp_path):
            raise PermissionError("busy")
        return unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail)
    with pytest.raises(PermissionError):
        _ = desktop.configure(
            tmp_path,
            URL,
            TOKEN,
            False,
            disconnect_path=claude_desktop_disconnect_path(),
        )
    status = desktop.configure(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )
    assert status["connected"] is False
    assert status["disconnect_pending"] is True
    assert not desktop.refresh_connected(
        tmp_path, URL, TOKEN, disconnect_path=claude_desktop_disconnect_path()
    )


@pytest.mark.parametrize("change", ["selection", "hybrid", "default"])
def test_retry_preserves_a_later_external_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    atomic = desktop.atomic_write_text

    def fail_mode(path: Path, content: str) -> None:
        if path == mode(tmp_path):
            raise PermissionError("test")
        atomic(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(desktop, "atomic_write_text", fail_mode)
        with pytest.raises(PermissionError):
            _ = desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    metadata = read(meta(tmp_path))
    if change == "selection":
        other = "11111111-1111-4111-8111-111111111111"
        write(
            tmp_path / "configLibrary" / f"{other}.json",
            {"inferenceProvider": "gateway"},
        )
        object_array(metadata["entries"]).append({"id": other, "name": "Other"})
        metadata["appliedId"] = other
    elif change == "hybrid":
        metadata["hybridPointer"] = {"bootstrapUrl": "https://example.test"}
    else:
        write(
            tmp_path / "configLibrary" / f"{desktop.DEFAULT_ID}.json",
            {"inferenceProvider": "gateway", "disableDeploymentModeChooser": True},
        )
    write(meta(tmp_path), metadata)
    before = {
        p: p.read_bytes()
        for p in tmp_path.rglob("*.json")
        if p not in {meta(tmp_path), profile(tmp_path), record, token_record()}
    }
    desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    expected = metadata | {
        "entries": [
            e for e in object_array(metadata["entries"]) if e["id"] != desktop.FCC_ID
        ]
    }
    assert read(meta(tmp_path)) == expected
    assert all(p.read_bytes() == content for p, content in before.items())
    assert not record.exists()
    assert not token_record().exists()
    assert not profile(tmp_path).exists()


def test_sealed_key_for_current_token_stays_connected_and_untouched(
    tmp_path: Path,
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    seal(tmp_path)
    before = profile(tmp_path).read_bytes()

    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is True
    )
    assert not desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)
    assert profile(tmp_path).read_bytes() == before


def test_sealed_key_for_an_old_token_is_replaced(tmp_path: Path) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    seal(tmp_path)

    assert (
        desktop.configure(tmp_path, URL, "new-token", disconnect_path=record)[
            "connected"
        ]
        is False
    )
    assert desktop.refresh_connected(tmp_path, URL, "new-token", disconnect_path=record)
    assert read(profile(tmp_path))["inferenceGatewayApiKey"] == "new-token"
    seal(tmp_path)
    assert (
        desktop.configure(tmp_path, URL, "new-token", disconnect_path=record)[
            "connected"
        ]
        is True
    )


@pytest.mark.parametrize("fingerprint", [None, "not json", {"sha256": "other"}])
def test_sealed_key_without_a_matching_fingerprint_is_replaced(
    tmp_path: Path, fingerprint: JsonValue
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    seal(tmp_path)
    if fingerprint is None:
        token_record().unlink()
    elif isinstance(fingerprint, str):
        _ = token_record().write_text(fingerprint)
    else:
        write(token_record(), fingerprint)

    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is False
    )
    assert desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)
    assert read(profile(tmp_path))["inferenceGatewayApiKey"] == TOKEN
    seal(tmp_path)
    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is True
    )


def test_failed_fingerprint_write_never_vouches_for_a_rotated_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    seal(tmp_path)
    atomic = desktop.atomic_write_text

    def fail_fingerprint(path: Path, content: str) -> None:
        if path == token_record():
            raise PermissionError("test")
        atomic(path, content)

    with monkeypatch.context() as patch:
        patch.setattr(desktop, "atomic_write_text", fail_fingerprint)
        with pytest.raises(PermissionError):
            _ = desktop.refresh_connected(
                tmp_path, URL, "new-token", disconnect_path=record
            )
    assert read(profile(tmp_path))["inferenceGatewayApiKey"] == "new-token"
    seal(tmp_path)

    assert (
        desktop.configure(tmp_path, URL, TOKEN, disconnect_path=record)["connected"]
        is False
    )
    assert desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)
    assert read(profile(tmp_path))["inferenceGatewayApiKey"] == TOKEN


def test_disconnect_removes_token_fingerprint(tmp_path: Path) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    assert token_record().exists()
    seal(tmp_path)

    assert (
        desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)[
            "connected"
        ]
        is False
    )
    assert not token_record().exists()
    assert not profile(tmp_path).exists()


@pytest.mark.parametrize(
    "record_value",
    [
        {},
        [],
        {"root": "elsewhere", "return_to_sign_in": True},
        {"return_to_sign_in": True},
        {"root": "ROOT", "return_to_sign_in": 1},
    ],
)
def test_invalid_disconnect_record_never_mutates_native_files(
    tmp_path: Path, record_value: JsonValue
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    if isinstance(record_value, dict) and record_value.get("root") == "ROOT":
        record_value = record_value | {"root": str(tmp_path.resolve())}
    write(record, record_value)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    for operation in (None, False, True):
        with pytest.raises(ValueError):
            _ = desktop.configure(
                tmp_path, URL, TOKEN, operation, disconnect_path=record
            )
    with pytest.raises(ValueError):
        _ = desktop.refresh_connected(tmp_path, URL, TOKEN, disconnect_path=record)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before


def test_default_collision_fails_before_record_or_native_mutation(
    tmp_path: Path,
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    write(
        tmp_path / "configLibrary" / f"{desktop.DEFAULT_ID}.json", {"user": "settings"}
    )
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    with pytest.raises(ValueError):
        _ = desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    assert not record.exists()
    assert {p: p.read_bytes() for p in tmp_path.rglob("*.json")} == before


def test_unrelated_invalid_profile_is_not_read_on_disconnect(tmp_path: Path) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    other = "11111111-1111-4111-8111-111111111111"
    other_path = tmp_path / "configLibrary" / f"{other}.json"
    _ = other_path.write_text("not json", encoding="utf-8")
    metadata = read(meta(tmp_path))
    object_array(metadata["entries"]).insert(0, {"id": other, "name": "Other"})
    write(meta(tmp_path), metadata)
    desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    assert other_path.read_text(encoding="utf-8") == "not json"


def test_pending_removal_handles_missing_profile_and_later_fcc_selection(
    tmp_path: Path,
) -> None:
    record = claude_desktop_disconnect_path()
    desktop.configure(tmp_path, URL, TOKEN, True, disconnect_path=record)
    profile(tmp_path).unlink()
    write(record, {"root": str(tmp_path.resolve()), "return_to_sign_in": False})
    result = desktop.configure(tmp_path, URL, TOKEN, False, disconnect_path=record)
    assert result["disconnect_pending"] is False
    assert read(meta(tmp_path))["appliedId"] == desktop.DEFAULT_ID
    assert read(mode(tmp_path))["deploymentMode"] == "1p"
