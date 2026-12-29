"""Capture the final request outcome at the API boundary."""

from collections.abc import Iterator
from typing import TYPE_CHECKING

import pytest
from loguru import logger

if TYPE_CHECKING:
    from loguru import Record


@pytest.fixture
def outcomes() -> Iterator[list[Record]]:
    records: list[Record] = []
    sink = logger.add(
        lambda message: records.append(message.record),
        level="INFO",
        filter=lambda record: record["extra"].get("event") == "request.completed",
    )
    try:
        yield records
    finally:
        logger.remove(sink)
