import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _script_text(name: str) -> str:
    return (_repo_root() / "scripts" / name).read_text(encoding="utf-8")


def _braced_body(text: str, declaration: str) -> str:
    start = text.index(declaration)
    brace_start = text.index("{", start)
    depth = 0

    for index, char in enumerate(text[brace_start:], start=brace_start):
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : index]

    raise AssertionError(f"Unclosed function body for {declaration}")


def _path_without_uv() -> str:
    uv_names = ("uv", "uv.exe", "uv.cmd", "uv.bat")
    entries = []
    for raw_entry in os.environ.get("PATH", "").split(os.pathsep):
        if raw_entry == "":
            continue
        entry = Path(raw_entry)
        if any((entry / name).exists() for name in uv_names):
            continue
        entries.append(raw_entry)
    return os.pathsep.join(entries)


def _shell_interpreter() -> str:
    sh = shutil.which("sh")
    if sh is None:
        pytest.skip("sh is not available on this platform")
    return sh


def _powershell_interpreter() -> str:
    pwsh = shutil.which("pwsh")
    if pwsh is None:
        pwsh = shutil.which("powershell")
    if pwsh is None:
        pytest.skip("PowerShell is not available on this platform")
    return pwsh


@pytest.mark.parametrize("script_name", ["ci.sh", "ci.ps1"])
@pytest.mark.parametrize("suffix", [".py", ".pyi"])
@pytest.mark.parametrize(
    ("before", "after", "directive"),
    [
        (" ", " ", "ignore[bad-assignment]"),
        (" ", " ", "ignore-errors"),
        ("", "", "ignore"),
    ],
)
def test_ci_rejects_pyrefly_suppressions(
    tmp_path: Path,
    script_name: str,
    suffix: str,
    before: str,
    after: str,
    directive: str,
) -> None:
    comment = f"#{before}pyrefly:{after}{directive}"
    assignment = "x: int = 'invalid'"
    source = (
        f"{comment}\n{assignment}\n"
        if directive == "ignore-errors"
        else f"{assignment}  {comment}\n"
    )
    _ = (tmp_path / f"sample{suffix}").write_text(source, encoding="utf-8")
    script = str(_repo_root() / "scripts" / script_name)
    if script_name == "ci.sh":
        command = [_shell_interpreter(), script, "--only", "suppressions"]
    else:
        command = [
            _powershell_interpreter(),
            "-NoProfile",
            "-File",
            script,
            "-Only",
            "suppressions",
        ]
    result = subprocess.run(
        command, cwd=tmp_path, text=True, capture_output=True, check=False
    )
    assert result.returncode != 0
    assert comment in result.stdout


def _pyrefly_check(sample: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pyrefly",
            "check",
            "--config",
            str(_repo_root() / "pyproject.toml"),
            "--output-format",
            "min-text",
            *options,
            str(sample),
        ],
        cwd=sample.parent,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("suffix", [".py", ".pyi"])
@pytest.mark.parametrize(
    ("source", "diagnostic"),
    [
        (
            "from typing import cast\nx: str\ny = cast(str, x)\n",
            "redundant-cast",
        ),
        (
            "from typing import Any\npayload: Any\nvalue = payload.get('name')\n",
            "explicit-any-use",
        ),
        ("from typing import Any\nx: Any\n", "explicit-any"),
        ("x: int = 'invalid'  # type:ignore\n", "bad-assignment"),
        ("x: int = 'invalid'  # pyrefly:\u0085ignore\n", "bad-assignment"),
        (f"# {'pyrefly: ignore-errors'}\nx: int = 'invalid'\n", "bad-assignment"),
    ],
)
def test_pyrefly_check_enforces_project_diagnostics(
    tmp_path: Path, suffix: str, source: str, diagnostic: str
) -> None:
    sample = tmp_path / f"sample{suffix}"
    _ = sample.write_text(source, encoding="utf-8")
    result = _pyrefly_check(sample)
    assert result.returncode == 1, result.stderr
    assert f"[{diagnostic}]" in result.stdout


def test_pyrefly_baseline_allows_only_recorded_occurrences(tmp_path: Path) -> None:
    sample = tmp_path / "sample.py"
    baseline = tmp_path / "baseline.json"

    def check(*options: str) -> subprocess.CompletedProcess[str]:
        return _pyrefly_check(sample, "--baseline", str(baseline), *options)

    # Both errors have the same kind and column in the same file.
    first = "x: int = 'bad'\n"
    _ = sample.write_text(first, encoding="utf-8")
    seed = check("--update-baseline")
    assert "[bad-assignment]" in seed.stdout, seed.stderr
    assert check("--error-stale-baseline").returncode == 0

    _ = sample.write_text(first + "y: int = 'bad'\n", encoding="utf-8")
    extra = check()
    assert extra.returncode == 1, extra.stderr
    assert extra.stdout.count("[bad-assignment]") == 1

    _ = sample.write_text("x: int = 1\n", encoding="utf-8")
    assert check("--error-stale-baseline").returncode == 1
    assert check("--prune-baseline").returncode == 0
    assert check("--error-stale-baseline").returncode == 0


def test_ci_sh_runs_ci_checks_in_order() -> None:
    text = _script_text("ci.sh")
    legacy_future_import = "from __future__ import " + "annotations"

    assert (
        'CHECK_ORDER="suppressions ruff-format ruff-check pyrefly pytest playwright macos-desktop"'
        in text
    )
    assert "grep -rE" in text
    assert "Fix the underlying type/import issue instead" in text
    assert legacy_future_import in text
    assert "legacy future annotations are not allowed" in text
    assert "--exclude-dir=.venv" in text
    assert "--exclude-dir=.git" in text
    assert "uv run ruff format" in text
    assert "uv run ruff format --check" not in text
    assert "uv run ruff check --fix" in text
    assert "uv run pyrefly check --error-stale-baseline" in text
    assert "uv run pytest -v --tb=short" in text
    assert "uv run playwright install chromium" in text
    assert "uv run pytest e2e -v --tb=short" in text
    assert "--only" in text
    assert "--skip" in text
    assert "--dry-run" in text
    assert "uv is required but was not found on PATH" in text
    assert "npm" not in text
    assert "--confcutdir=smoke/desktop" in text
    assert "uv self update" not in text


def test_ci_sh_dry_run_does_not_require_uv() -> None:
    result = subprocess.run(
        [
            _shell_interpreter(),
            str(_repo_root() / "scripts" / "ci.sh"),
            "--only",
            "pytest",
            "--dry-run",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "+ uv run pytest -v --tb=short" in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_sh_playwright_dry_run_prints_browser_and_test_commands() -> None:
    result = subprocess.run(
        [
            _shell_interpreter(),
            str(_repo_root() / "scripts" / "ci.sh"),
            "--only",
            "playwright",
            "--dry-run",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "+ uv run playwright install chromium" in result.stdout
    assert "+ uv run pytest e2e -v --tb=short" in result.stdout
    assert "uv is required" not in result.stderr


@pytest.mark.parametrize(
    ("check_id", "command"),
    [
        ("ruff-format", "+ uv run ruff format"),
        ("ruff-check", "+ uv run ruff check --fix"),
        ("macos-desktop", "+ uv run --locked python scripts/build_macos_launcher.py"),
    ],
)
def test_ci_sh_dry_run_prints_local_ruff_repair_commands(
    check_id: str, command: str
) -> None:
    result = subprocess.run(
        [
            _shell_interpreter(),
            str(_repo_root() / "scripts" / "ci.sh"),
            "--only",
            check_id,
            "--dry-run",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert command in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_sh_suppression_only_does_not_require_uv() -> None:
    result = subprocess.run(
        [
            _shell_interpreter(),
            str(_repo_root() / "scripts" / "ci.sh"),
            "--only",
            "suppressions",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Ban suppressions and legacy annotations" in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_sh_is_tracked_executable() -> None:
    result = subprocess.run(
        ["git", "ls-files", "--stage", "scripts/ci.sh"],
        cwd=_repo_root(),
        text=True,
        capture_output=True,
        check=True,
    )

    assert result.stdout.startswith("100755 ")


def test_ci_sh_fail_fast_runs_checks_sequentially() -> None:
    text = _script_text("ci.sh")
    main = text[text.index('parse_args "$@"') :]

    suppress_index = text.index("run_suppressions()")
    ruff_format_index = text.index("run_ruff_format()")
    ruff_check_index = text.index("run_ruff_check()")
    pyrefly_index = text.index("run_pyrefly()")
    pytest_index = text.index("run_pytest()")
    playwright_index = text.index("run_playwright()")

    assert (
        suppress_index
        < ruff_format_index
        < ruff_check_index
        < pyrefly_index
        < pytest_index
        < playwright_index
    )
    assert "for check_id in $CHECK_ORDER" in main


def test_ci_ps1_runs_ci_checks_in_order() -> None:
    text = _script_text("ci.ps1")
    legacy_future_import = "from __future__ import " + "annotations"

    assert '"suppressions"' in text
    assert '"ruff-format"' in text
    assert '"ruff-check"' in text
    assert '"run", "pyrefly", "check", "--error-stale-baseline"' in text
    assert '"pytest"' in text
    assert '"playwright"' in text
    assert "Select-String -Pattern" in text
    assert "Fix the underlying type/import issue instead" in text
    assert legacy_future_import in text
    assert "legacy future annotations are not allowed" in text
    assert ".venv" in text
    assert ".git" in text
    assert '"run", "ruff", "format"' in text
    assert '"format", "--check"' not in text
    assert '"run", "ruff", "check", "--fix"' in text
    assert '"-v", "--tb=short"' in text
    assert '"run", "playwright", "install", "chromium"' in text
    assert '"run", "pytest", "e2e", "-v", "--tb=short"' in text
    assert "-Only" in text
    assert "-Skip" in text
    assert "-DryRun" in text
    assert "uv is required but was not found on PATH" in text
    assert "npm" not in text
    assert "--confcutdir=smoke/desktop" in text
    assert "uv self update" not in text


def test_ci_ps1_dry_run_does_not_require_uv() -> None:
    result = subprocess.run(
        [
            _powershell_interpreter(),
            "-NoProfile",
            "-File",
            str(_repo_root() / "scripts" / "ci.ps1"),
            "-Only",
            "pytest",
            "-DryRun",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "+ uv run pytest -v --tb=short" in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_ps1_playwright_dry_run_prints_browser_and_test_commands() -> None:
    result = subprocess.run(
        [
            _powershell_interpreter(),
            "-NoProfile",
            "-File",
            str(_repo_root() / "scripts" / "ci.ps1"),
            "-Only",
            "playwright",
            "-DryRun",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "+ uv run playwright install chromium" in result.stdout
    assert "+ uv run pytest e2e -v --tb=short" in result.stdout
    assert "uv is required" not in result.stderr


@pytest.mark.parametrize(
    ("check_id", "command"),
    [
        ("ruff-format", "+ uv run ruff format"),
        ("ruff-check", "+ uv run ruff check --fix"),
    ],
)
def test_ci_ps1_dry_run_prints_local_ruff_repair_commands(
    check_id: str, command: str
) -> None:
    result = subprocess.run(
        [
            _powershell_interpreter(),
            "-NoProfile",
            "-File",
            str(_repo_root() / "scripts" / "ci.ps1"),
            "-Only",
            check_id,
            "-DryRun",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert command in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_ps1_suppression_only_does_not_require_uv() -> None:
    result = subprocess.run(
        [
            _powershell_interpreter(),
            "-NoProfile",
            "-File",
            str(_repo_root() / "scripts" / "ci.ps1"),
            "-Only",
            "suppressions",
        ],
        cwd=_repo_root(),
        env={**os.environ, "PATH": _path_without_uv()},
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0
    assert "Ban suppressions and legacy annotations" in result.stdout
    assert "uv is required" not in result.stderr


def test_ci_ps1_suppression_scan_warns_when_paths_are_unreadable() -> None:
    body = _braced_body(_script_text("ci.ps1"), "function Invoke-SuppressionsCheck")

    assert "-Include *.py,*.pyi" in body
    assert body.count("-ErrorVariable +scanErrors") == 2
    assert "Write-Warning" in body


def test_ci_ps1_fail_fast_runs_checks_sequentially() -> None:
    text = _script_text("ci.ps1")

    assert "foreach ($checkId in $CheckOrder)" in text
    assert "Invoke-SuppressionsCheck" in text
    assert "Invoke-RuffFormatCheck" in text
    assert "Invoke-RuffLintCheck" in text
    assert "Invoke-PyreflyCheck" in text
    assert "Invoke-PytestCheck" in text
    assert "Invoke-PlaywrightCheck" in text

    suppress_index = text.index("function Invoke-SuppressionsCheck")
    ruff_format_index = text.index("function Invoke-RuffFormatCheck")
    ruff_check_index = text.index("function Invoke-RuffLintCheck")
    pyrefly_index = text.index("function Invoke-PyreflyCheck")
    pytest_index = text.index("function Invoke-PytestCheck")
    playwright_index = text.index("function Invoke-PlaywrightCheck")

    assert (
        suppress_index
        < ruff_format_index
        < ruff_check_index
        < pyrefly_index
        < pytest_index
        < playwright_index
    )
