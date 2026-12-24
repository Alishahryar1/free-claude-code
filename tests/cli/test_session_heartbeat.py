import json
from unittest.mock import patch
from urllib.request import Request

import pytest

from free_claude_code.cli.launchers import common


class _Response:
    status = 200

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def test_client_process_heartbeats_until_exit_then_closes_session() -> None:
    requests: list[Request] = []

    def open_request(request: Request, *, timeout: float) -> _Response:
        assert timeout == common.SESSION_HEARTBEAT_TIMEOUT_SECONDS
        requests.append(request)
        return _Response()

    class Process:
        pid = 123

        @staticmethod
        def wait() -> int:
            return 0

    with (
        patch.object(common.subprocess, "Popen", return_value=Process()),
        patch.object(common, "open_local_request", side_effect=open_request),
        patch.object(common, "register_pid"),
        patch.object(common, "unregister_pid"),
        pytest.raises(SystemExit) as exit_info,
    ):
        common.run_client_process(
            command=["client"],
            env={},
            binary_name="client",
            display_name="Test client",
            install_hint="install it",
            proxy_root_url="http://127.0.0.1:8082",
            launch_id="tmux:%4",
        )

    assert exit_info.value.code == 0
    assert [request.get_method() for request in requests] == ["POST", "DELETE"]
    assert all(
        request.get_header("X-fcc-launch-id") == "tmux:%4" for request in requests
    )
    request_data = requests[0].data
    assert isinstance(request_data, bytes)
    assert json.loads(request_data) == {"client": "Test client"}
