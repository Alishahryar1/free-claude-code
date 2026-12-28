"""Tests for the checkout-local uv installer."""

import os
import subprocess
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[2] / "scripts" / "install-local.sh"


def test_local_installer_dry_run_targets_this_checkout() -> None:
    result = subprocess.run(
        [str(INSTALLER), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )

    assert f"uv tool install --force --python 3.14.10 {INSTALLER.parents[1]}" in (
        result.stdout
    )


def test_local_installer_refuses_to_replace_a_running_server(
    tmp_path: Path,
) -> None:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_ps = fake_bin / "ps"
    fake_ps.write_text(
        "#!/bin/sh\nprintf '%s\\n' "
        "'4321 /home/test/.local/bin/fcc-server --auto-started'\n",
        encoding="utf-8",
    )
    fake_ps.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = f"{fake_bin}:{environment['PATH']}"

    result = subprocess.run(
        [str(INSTALLER)],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    assert result.returncode != 0
    assert "fcc-server (PID 4321)" in result.stderr
    assert "Stop FCC and its launchers before replacing" in result.stderr
