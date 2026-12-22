"""Version 7: reconcile schema and retired-model migrations from merged histories."""

import sqlite3

from . import v0006_code_harnesses, v0006_retired_nvidia_models


def upgrade(connection: sqlite3.Connection) -> None:
    schema = connection.execute(
        "SELECT sql FROM sqlite_schema WHERE type='table' AND name='code_sessions'"
    ).fetchone()
    if schema is None or "'claude_code'" not in schema[0]:
        v0006_code_harnesses.upgrade(connection)
    v0006_retired_nvidia_models.upgrade(connection)
