"""Summarize smoke JSON reports for local and workflow triage."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tests.wire_payload import decode_object, object_array


@dataclass(frozen=True, slots=True)
class SmokeSummary:
    reports: int
    outcomes: int
    classifications: dict[str, int]

    @property
    def has_regression(self) -> bool:
        return any(
            self.classifications.get(kind, 0) > 0
            for kind in ("product_failure", "harness_bug")
        )


def summarize_reports(results_dir: Path) -> SmokeSummary:
    """Read all report JSON files and count outcome classifications."""
    counts: Counter[str] = Counter()
    reports = 0
    outcomes = 0
    for path in sorted(results_dir.glob("report-*.json")):
        reports += 1
        payload = decode_object(path.read_text(encoding="utf-8"))
        for outcome in object_array(payload.get("outcomes", [])):
            outcomes += 1
            classification = outcome.get("classification")
            counts[str(classification) if bool(classification) else "unknown"] += 1
    return SmokeSummary(
        reports=reports,
        outcomes=outcomes,
        classifications=dict(sorted(counts.items())),
    )


def format_summary(summary: SmokeSummary) -> str:
    """Return a compact human-readable summary."""
    parts = [
        f"reports={summary.reports}",
        f"outcomes={summary.outcomes}",
    ]
    parts.extend(f"{name}={count}" for name, count in summary.classifications.items())
    status = "regression" if summary.has_regression else "ok"
    return f"smoke_summary status={status} " + " ".join(parts)
