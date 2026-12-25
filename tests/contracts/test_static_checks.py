import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_hooks_reject_suppressions_and_legacy_annotations(tmp_path: Path) -> None:
    banned = {
        "suppressions": [
            f"x = 1  # {'type'}: ignore",
            f"x = 1  # {'ty'}: ignore",
            f"x = 1  # {'pyrefly'}: ignore[bad-assignment]",
            f"# {'pyrefly'}: ignore-errors",
            f"x = 1  #{'pyrefly'}:ignore",
        ],
        "legacy-annotations": [f"from __future__ import {'annotations'}"],
    }
    _ = shutil.copy(_repo_root() / ".pre-commit-config.yaml", tmp_path)
    _ = subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    for hook, lines in banned.items():
        for number, line in enumerate(lines):
            for suffix in ("py", "pyi"):
                sample = tmp_path / f"{hook}{number}.{suffix}"
                _ = sample.write_text(f"{line}\n", encoding="utf-8")
    _ = subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)

    for hook, lines in banned.items():
        result = subprocess.run(
            [sys.executable, "-m", "prek", "run", hook, "--all-files"],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 1, result.stderr
        for number, line in enumerate(lines):
            for suffix in ("py", "pyi"):
                assert f"{hook}{number}.{suffix}:1:{line}" in result.stdout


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
