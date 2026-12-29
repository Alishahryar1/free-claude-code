"""Exercise release selection and handoff without installing anything."""

import contextlib
import http.server
import os
import shutil
import subprocess
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Protocol, override

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "https://github.com/Alishahryar1/free-claude-code"
RAW = "https://raw.githubusercontent.com/Alishahryar1/free-claude-code"
FORK_RAW = "https://raw.githubusercontent.com/hsxtheemperor/free-claude-code"
DEFAULT_METADATA = (
    '[project]\nrequires-python = "==3.14.10"\n'
    '[tool.uv]\nrequired-version = ">=0.13.7"\n'
)


@contextlib.contextmanager
def release_server(
    body: str,
    target: str = "v2.0.0",
    status: int = 200,
    metadata: str = DEFAULT_METADATA,
) -> Generator[tuple[str, list[str]]]:
    requests = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            if self.path == "/repo/releases/latest":
                self.send_response(302)
                # If incorrectly resolved again, the new latest release wins.
                selected = target if requests.count(self.path) == 1 else "v3.0.0"
                self.send_header("Location", f"/repo/releases/tag/{selected}")
                payload = b""
            else:
                installer = "/scripts/install." in self.path
                self.send_response(status if installer else 200)
                if self.path.endswith("/pyproject.toml"):
                    payload = metadata.encode()
                else:
                    payload = (
                        body.replace(RAW, f"http://127.0.0.1:{server.server_port}/raw")
                        .replace(FORK_RAW, f"http://127.0.0.1:{server.server_port}/raw")
                        .replace(
                            REPOSITORY, f"http://127.0.0.1:{server.server_port}/repo"
                        )
                        .encode()
                        if installer
                        else b"release page"
                    )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            _ = self.wfile.write(payload)

        @override
        def log_message(self, format: object, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class _RunInstaller(Protocol):
    def __call__(
        self,
        url: str,
        *args: str,
        version: str = "",
        marker: str = "",
        input: str = "yes\n",
        body: str | None = None,
        inspect_environment: bool = False,
        invocation: str | None = None,
    ) -> subprocess.CompletedProcess[str]: ...


type InstallerEntry = tuple[bool, str, _RunInstaller]


@pytest.fixture(params=["sh", "powershell", "pwsh"])
def installer_entry(
    request: pytest.FixtureRequest,
    tmp_path: Path,
    powershell_module_paths: dict[str, str],
) -> InstallerEntry:
    shell_name: object = getattr(request, "param", None)
    assert isinstance(shell_name, str)
    windows = shell_name != "sh"
    if windows != (os.name == "nt"):
        pytest.skip("installer_entry is tested on its native platform")
    shell_path = shutil.which(shell_name)
    if shell_path is None:
        pytest.skip(f"{shell_name} is unavailable")
    shell: str = shell_path
    suffix = "ps1" if windows else "sh"
    script = tmp_path / f"install.{suffix}"
    env = os.environ | {
        "FCC_INSTALL_VERSION": "",
        "_FCC_INSTALLER_RELEASE": "",
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
    }
    if not windows:
        fake_bin = tmp_path / "fake-bin"
        fake_bin.mkdir()
        pgrep = fake_bin / "pgrep"
        _ = pgrep.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        pgrep.chmod(0o755)
        env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
    if windows:
        env["PSModulePath"] = powershell_module_paths[shell]
        env["LOCALAPPDATA"] = str(tmp_path / "local")
        env["APPDATA"] = str(tmp_path / "roaming")

    def run(
        url: str,
        *args: str,
        version: str = "",
        marker: str = "",
        input: str = "yes\n",
        body: str | None = None,
        inspect_environment: bool = False,
        invocation: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        source = (
            body
            if body is not None
            else (ROOT / f"scripts/install.{suffix}").read_text(encoding="utf-8")
        )
        _ = script.write_text(
            source.replace(RAW, url + "/raw")
            .replace(FORK_RAW, url + "/raw")
            .replace(REPOSITORY, url + "/repo"),
            encoding="utf-8",
        )
        if inspect_environment or invocation is not None:
            wrapper = tmp_path / "observe.ps1"
            _ = wrapper.write_text(
                "try { & '"
                + str(script).replace("'", "''")
                + "' "
                + (invocation if invocation not in (None, "") else "@args")
                + " } finally { "
                'Write-Output "restored:$env:FCC_INSTALL_VERSION|$env:_FCC_INSTALLER_RELEASE" }',
                encoding="utf-8",
            )
            executed_script = wrapper
        else:
            executed_script = script
        command = (
            [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
            if windows
            else [shell]
        )
        return subprocess.run(
            [*command, str(executed_script), *args],
            env=env
            | {"FCC_INSTALL_VERSION": version, "_FCC_INSTALLER_RELEASE": marker},
            input=input,
            capture_output=True,
            text=True,
            timeout=30,
        )

    return windows, suffix, run


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("exit_code", [0, 23])
def test_installer_entry_freezes_release_and_preserves_invocation(
    installer_entry: InstallerEntry, explicit: bool, exit_code: int
) -> None:
    windows, suffix, run = installer_entry
    if not windows:
        pytest.skip(
            "Fork shell installer defaults to its main branch, not latest releases"
        )
    if windows:
        body = 'param([switch] $VoiceLocal, [string] $TorchBackend, [switch] $RtkHeadroom)\n$answer = Read-Host\nWrite-Output "installed:$env:FCC_INSTALL_VERSION|$VoiceLocal|$TorchBackend|$RtkHeadroom|$answer"\n'
        args = [
            "-VoiceLocal",
            "-TorchBackend",
            "custom backend 'quoted'",
            "-RtkHeadroom",
        ]
        expected = "installed:2.0.0|True|custom backend 'quoted'|True|yes"
    else:
        body = 'read -r answer\nprintf "installed:%s|%s|%s|%s|%s|%s\\n" "$FCC_INSTALL_VERSION" "$1" "$2" "$3" "$4" "$answer"\n'
        args = [
            "--voice-local",
            "--torch-backend",
            "custom backend 'quoted'",
            "--rtk-headroom",
        ]
        expected = "installed:2.0.0|--voice-local|--torch-backend|custom backend 'quoted'|--rtk-headroom|yes"
    body += f"exit {exit_code}\n"
    with release_server(body) as (url, requests):
        result = run(url, *args, version="2.0.0" if explicit else "")
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert expected in result.stdout
    assert requests == (
        [] if explicit else ["/repo/releases/latest", "/repo/releases/tag/v2.0.0"]
    ) + [f"/raw/v2.0.0/scripts/install.{suffix}"]


@pytest.mark.parametrize(
    "target",
    [
        "v2.0.0rc1",
        "v02.0.0",
        "v2.0.0?query=1",
        "v2.0.0#fragment",
        "v2.0.0/extra",
        "../../other",
    ],
)
def test_installer_entry_rejects_invalid_selected_release(
    installer_entry: InstallerEntry, target: str
) -> None:
    windows, _, run = installer_entry
    if not windows:
        pytest.skip(
            "Fork shell installer defaults to its main branch, not latest releases"
        )
    with release_server("exit 0", target=target) as (url, requests):
        result = run(url)
    assert result.returncode != 0
    assert not any("/scripts/" in request for request in requests)


@pytest.mark.parametrize("body,status", [("", 200), ("exit 0", 503), ("if (", 200)])
def test_installer_entry_rejects_bad_installer_download(
    installer_entry: InstallerEntry, body: str, status: int
) -> None:
    windows, _, run = installer_entry
    if not windows:
        pytest.skip(
            "Fork shell installer defaults to its main branch, not latest releases"
        )
    with release_server(body, status=status) as (url, requests):
        result = run(url)
    assert result.returncode != 0
    assert requests[0] == "/repo/releases/latest"
    assert "2.0.0" in result.stdout + result.stderr


@pytest.mark.parametrize("entry_state", ["fresh", "pinned", "tagged"])
def test_installer_entry_and_tagged_installer_share_release_metadata(
    installer_entry: InstallerEntry, entry_state: str
) -> None:
    windows, suffix, run = installer_entry
    source = (ROOT / f"scripts/install.{suffix}").read_text(encoding="utf-8")
    # Stop at the host-mutation boundary, after the real tagged metadata loader.
    if windows:
        source = source.replace(
            "\nInitialize-InstallLog\n",
            '\nWrite-Output "toolchain:$FccInstallVersion|$PythonRequest|$MinUvVersion|$env:_FCC_INSTALLER_RELEASE"\nreturn\nInitialize-InstallLog\n',
        )
        expected = "toolchain:2.0.0|cpython-3.15.2-windows-x86_64-none|0.14.2|\n"
    else:
        source = source.replace(
            "\ninitialize_install_log\n",
            '\nprintf "toolchain:%s|%s|%s|%s\\n" "$fcc_install_version" "$PYTHON_VERSION" "$MIN_UV_VERSION" "${_FCC_INSTALLER_RELEASE-unset}"\nexit 0\ninitialize_install_log\n',
        )
        selected_version = "" if entry_state == "fresh" else "2.0.0"
        expected = f"toolchain:{selected_version}|3.15.2|0.14.2|unset\n"
    metadata = '[project]\nrequires-python = "==3.15.2"\n[tool.uv]\nrequired-version = ">=0.14.2"\n'
    with release_server(source, metadata=metadata) as (url, requests):
        result = run(
            url,
            version="2.0.0" if entry_state != "fresh" else "",
            marker="2.0.0" if entry_state == "tagged" else "",
            body=source,
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count(expected) == 1
    assert "Installation plan:" not in result.stdout
    assert "Installer log:" not in result.stdout
    expected_ref = "v2.0.0" if windows or entry_state != "fresh" else "main"
    expected_requests = [f"/raw/{expected_ref}/pyproject.toml"]
    if windows:
        if entry_state != "tagged":
            expected_requests.insert(0, f"/raw/v2.0.0/scripts/install.{suffix}")
        if entry_state == "fresh":
            expected_requests[:0] = [
                "/repo/releases/latest",
                "/repo/releases/tag/v2.0.0",
            ]
    assert requests == expected_requests


@pytest.mark.parametrize("failure", [False, True])
def test_powershell_installer_entry_restores_release_environment(
    installer_entry: InstallerEntry, failure: bool
) -> None:
    windows, _, run = installer_entry
    if not windows:
        pytest.skip("POSIX exec does not modify its parent environment")
    body = (
        'Write-Output "selected:$env:FCC_INSTALL_VERSION|$env:_FCC_INSTALLER_RELEASE"\n'
    )
    if failure:
        body += "throw 'selected installer failed'"
    with release_server(body) as (url, _):
        result = run(url, inspect_environment=True)
    assert (result.returncode != 0) == failure, result.stdout + result.stderr
    assert "selected:2.0.0|2.0.0" in result.stdout
    assert "restored:|\n" in result.stdout


@pytest.mark.parametrize(
    "version,marker", [("", "2.0.0"), ("2.0.0", "3.0.0"), ("2.0.0", "2.0.0\n3.0.0")]
)
def test_invalid_handoff_is_rejected_before_download(
    installer_entry: InstallerEntry, version: str, marker: str
) -> None:
    _, _, run = installer_entry
    with release_server("exit 0") as (url, requests):
        result = run(url, version=version, marker=marker)
    assert result.returncode != 0
    assert requests == []
    assert "handoff" in result.stdout + result.stderr


def test_existing_backend_binding_is_preserved(installer_entry: InstallerEntry) -> None:
    windows, _, run = installer_entry
    if not windows:
        pytest.skip(
            "Fork shell installer defaults to its main branch, not latest releases"
        )
    body = """param([switch] $VoiceLocal, [string] $TorchBackend, [switch] $RtkHeadroom)
Write-Output "bound:$($PSBoundParameters.ContainsKey('RtkHeadroom'))|$RtkHeadroom|[$TorchBackend]"
"""
    expected = "bound:True|False|[ ]"
    with release_server(body) as (url, _):
        result = run(
            url, invocation="-VoiceLocal -TorchBackend ' ' -RtkHeadroom:$false"
        )
    assert result.returncode == 0, result.stdout + result.stderr
    assert expected in result.stdout
