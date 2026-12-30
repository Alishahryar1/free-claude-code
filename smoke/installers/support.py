"""Host PowerShell discovery and executable fixtures for installer smoke tests."""

import shutil
from pathlib import Path

POWERSHELLS = tuple(
    dict.fromkeys(
        path
        for name in ("pwsh", "powershell")
        if (path := shutil.which(name)) is not None
    )
)
POWERSHELL_PARAMS = POWERSHELLS if len(POWERSHELLS) > 0 else (None,)


def powershell_id(path: str | None) -> str:
    return Path(path).name if path is not None else "unavailable"


def write_executable(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
