import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.applications import FastAPI
from fastapi.testclient import TestClient

from free_claude_code.config.settings import Settings
from tests.api.support import create_test_app

NOW = datetime.now(UTC).isoformat()


def _local_client(app: FastAPI) -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))


def _seed(path: Path) -> None:
    rows = [
        {
            "ts": NOW,
            "session": "s1",
            "turn": "t1",
            "proposed": "light",
            "locked": "light",
            "served": "light",
            "model": "open_router/cheap",
            "confidence": 1.0,
            "reasons": ["light_keyword"],
            "secondary": False,
            "escalations": [],
            "input_tokens": 1000,
            "latency_ms": 50,
            "classifier_ms": 0,
        },
        {
            "ts": NOW,
            "session": "s1",
            "turn": "t2",
            "proposed": "heavy",
            "locked": "heavy",
            "served": "heavy",
            "model": "open_router/dear",
            "confidence": 1.0,
            "reasons": ["heavy_keyword"],
            "secondary": False,
            "escalations": [],
            "input_tokens": 2000,
            "latency_ms": 900,
            "classifier_ms": 0,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _app_with_log(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FastAPI:
    log = tmp_path / "decisions.jsonl"
    _seed(log)
    monkeypatch.setattr(
        "free_claude_code.api.admin_routing_routes.log_path", lambda: log
    )
    return create_test_app(
        Settings(model="open_router/cheap", auto_routing_enabled=True)
    )


def test_missing_log_returns_empty_summary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "free_claude_code.api.admin_routing_routes.log_path",
        lambda: tmp_path / "absent.jsonl",
    )
    client = _local_client(create_test_app(Settings(model="open_router/cheap")))
    body = client.get("/admin/api/routing").json()
    assert body["window"]["records"] == 0
    assert body["models"] == []


def test_seeded_log_reports_tier_mix_and_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _local_client(_app_with_log(monkeypatch, tmp_path))
    body = client.get("/admin/api/routing?since=24h").json()
    assert body["window"]["records"] == 2
    assert body["tier_mix"] == {"light": 1, "standard": 0, "heavy": 1}
    assert {m["model"] for m in body["models"]} == {
        "open_router/cheap",
        "open_router/dear",
    }
    assert len(body["tail"]) == 2


def test_prices_not_configured_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No model prices and all-zero tier prices must not look like a real $0."""
    client = _local_client(_app_with_log(monkeypatch, tmp_path))
    body = client.get("/admin/api/routing?since=24h").json()
    assert body["cost"]["prices_configured"] is False


def test_configured_tier_price_marks_prices_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log = tmp_path / "decisions.jsonl"
    _seed(log)
    monkeypatch.setattr(
        "free_claude_code.api.admin_routing_routes.log_path", lambda: log
    )
    client = _local_client(
        create_test_app(
            Settings(
                model="open_router/cheap",
                auto_routing_enabled=True,
                auto_routing_prices='{"light":0,"standard":1,"heavy":3}',
            )
        )
    )
    body = client.get("/admin/api/routing?since=24h").json()
    assert body["cost"]["prices_configured"] is True
    assert body["cost"]["baseline_heavy_usd"] > 0


def test_tail_after_offset_returns_only_new_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _app_with_log(monkeypatch, tmp_path)
    client = _local_client(app)
    first = client.get("/admin/api/routing?since=24h").json()
    log = tmp_path / "decisions.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "ts": NOW,
                    "session": "s2",
                    "turn": "t3",
                    "proposed": "standard",
                    "locked": "standard",
                    "served": "standard",
                    "model": "open_router/mid",
                    "confidence": 1.0,
                    "reasons": ["tools"],
                    "secondary": False,
                    "escalations": [],
                    "input_tokens": 500,
                    "latency_ms": 100,
                    "classifier_ms": 0,
                }
            )
            + "\n"
        )
    tail = client.get(
        f"/admin/api/routing?since=24h&after={first['window']['after']}"
    ).json()
    assert len(tail["tail"]) == 1
    assert tail["tail"][0]["model"] == "open_router/mid"


def test_non_loopback_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _app_with_log(monkeypatch, tmp_path)
    client = TestClient(app, base_url="http://example.test", client=("10.1.2.3", 50000))
    assert client.get("/admin/api/routing").status_code == 403


def test_routing_asset_and_page_are_served() -> None:
    from free_claude_code.core.version import package_version

    client = _local_client(create_test_app(Settings(model="open_router/cheap")))
    assert client.get("/admin/routing").status_code == 200
    asset = client.get(f"/admin/assets/{package_version()}/routing.js")
    assert asset.status_code == 200
    assert "RoutingDashboard" in asset.text


def test_negative_after_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _local_client(_app_with_log(monkeypatch, tmp_path))
    response = client.get("/admin/api/routing?since=24h&after=-1")
    assert response.status_code == 400


def test_bad_ts_and_missing_fields_are_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app = _app_with_log(monkeypatch, tmp_path)
    log = tmp_path / "decisions.jsonl"
    with log.open("a", encoding="utf-8") as handle:
        handle.write('{"ts": "2026-12-13T12:00:00", "served": "light"}\n')
        handle.write('{"ts": "2026-12-13T12:00:00+00:00"}\n')
    response = _local_client(app).get("/admin/api/routing?since=24h")
    assert response.status_code == 200
    body = response.json()
    assert body["window"]["records"] == 2
    assert body["window"]["skipped_lines"] == 2
