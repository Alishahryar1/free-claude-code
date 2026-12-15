"""Append-only JSONL log of ``auto`` routing decisions.

Records hold metadata only: no prompt, response, or tool text.
"""

import contextlib
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from free_claude_code.config import paths

from .auto import AutoDecision
from .capability import request_needs


@dataclass(frozen=True, slots=True)
class DecisionRecord:
    ts: str
    session: str
    turn: str
    proposed: str
    locked: str
    served: str
    model: str
    confidence: float
    reasons: tuple[str, ...]
    secondary: bool
    escalations: tuple[str, ...]
    input_tokens: int
    latency_ms: int
    classifier_ms: int = 0


ROTATE_SUFFIX = ".1"


def log_path() -> Path:
    return paths.config_dir_path() / "routing" / "decisions.jsonl"


def rotated_path(path: Path) -> Path:
    """The single archived generation kept beside the active log."""
    return path.with_name(path.name + ROTATE_SUFFIX)


def _rotate_if_needed(path: Path, max_bytes: int) -> None:
    """Move the log aside once it passes ``max_bytes``, keeping one archive.

    The dashboard reads only the active file, so rotation deliberately drops
    older decisions from the UI. The archive stays for manual inspection.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size < max_bytes:
        return
    archive = rotated_path(path)
    with contextlib.suppress(FileNotFoundError):
        archive.unlink()
    # Another process may be mid-rename; keep appending rather than lose data.
    with contextlib.suppress(OSError):
        path.rename(archive)


MAX_LOG_BYTES = 32 * 1024 * 1024


def append_record(
    record: DecisionRecord,
    path: Path | None = None,
    *,
    max_bytes: int = MAX_LOG_BYTES,
) -> None:
    target = path or log_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    _rotate_if_needed(target, max_bytes)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def record_auto_decision(
    decision: AutoDecision,
    raw: Mapping[str, object],
    *,
    latency_ms: int,
    escalation: str | None = None,
    classifier_ms: int = 0,
) -> None:
    """Persist one decision. Logging failures never fail the request."""
    session = (
        "none"
        if decision.session is None
        else hashlib.sha256(decision.session.encode()).hexdigest()[:12]
    )
    escalations = decision.escalations + ((escalation,) if escalation else ())
    record = DecisionRecord(
        ts=datetime.now(UTC).isoformat(),
        session=session,
        turn=decision.turn,
        proposed=decision.proposed.value,
        locked=decision.locked.value,
        served=decision.served.value,
        model=decision.model,
        confidence=decision.confidence,
        reasons=decision.reasons,
        secondary=decision.secondary,
        escalations=escalations,
        input_tokens=request_needs(raw).input_tokens,
        latency_ms=latency_ms,
        classifier_ms=classifier_ms,
    )
    try:
        append_record(record)
    except OSError as exc:
        logger.warning("AUTO decision log write failed: {}", type(exc).__name__)
