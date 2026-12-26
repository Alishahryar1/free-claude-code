"""Ordered FCC database history. Published migrations are immutable.

Add the next numbered module and append its upgrade function here. The runner
owns transactions and user_version. Migrations use explicit execute statements,
never executescript, and must not import mutable domain models or serializers.
"""

import sqlite3
from collections.abc import Callable

from .v0001_code_schema import upgrade as upgrade_code_schema
from .v0002_code_permissions import upgrade as upgrade_code_permissions
from .v0003_code_context_usage import upgrade as upgrade_code_context_usage
from .v0004_messaging_schema import upgrade as upgrade_messaging_schema
from .v0005_active_code_prompts import upgrade as upgrade_active_code_prompts
from .v0006_code_harnesses import upgrade as upgrade_code_harnesses
from .v0007_merge_reconcile import upgrade as upgrade_merge_reconcile

MIGRATIONS: tuple[tuple[int, Callable[[sqlite3.Connection], None]], ...] = (
    (1, upgrade_code_schema),
    (2, upgrade_code_permissions),
    (3, upgrade_code_context_usage),
    (4, upgrade_messaging_schema),
    (5, upgrade_active_code_prompts),
    (6, upgrade_code_harnesses),
    (7, upgrade_merge_reconcile),
)
