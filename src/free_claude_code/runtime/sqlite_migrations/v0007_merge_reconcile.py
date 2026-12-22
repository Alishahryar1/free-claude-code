"""Version 7: reconcile schema and retired-model migrations from merged histories."""

import sqlite3
from typing import cast

from .v0006_code_harnesses import upgrade as upgrade_code_harnesses
from .v0006_retired_nvidia_models import upgrade as upgrade_retired_nvidia_models


def upgrade(connection: sqlite3.Connection) -> None:
    schema = cast(
        tuple[object, ...] | None,
        connection.execute(
            "SELECT sql FROM sqlite_schema WHERE type='table' AND name='code_sessions'"
        ).fetchone(),
    )
    schema_sql = ""
    if schema is not None and len(schema) > 0 and isinstance(schema[0], str):
        schema_sql = schema[0]
    if "'claude_code'" not in schema_sql:
        upgrade_code_harnesses(connection)
    upgrade_retired_nvidia_models(connection)
