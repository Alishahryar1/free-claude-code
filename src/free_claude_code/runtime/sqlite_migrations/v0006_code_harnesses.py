"""Version 6: allow Code sessions to select Claude Code as a harness."""

import sqlite3

_TABLES = (
    """CREATE TABLE code_sessions_new(
    id TEXT PRIMARY KEY NOT NULL, cwd TEXT NOT NULL, model TEXT NOT NULL, reasoning_effort TEXT,
    harness TEXT NOT NULL CHECK(harness IN ('codex','claude_code')), title TEXT NOT NULL,
    title_search TEXT NOT NULL, cwd_search TEXT NOT NULL,
    auto_title INTEGER NOT NULL CHECK(auto_title IN (0,1)), native_thread_id TEXT,
    native_may_have_input INTEGER NOT NULL CHECK(native_may_have_input IN (0,1)),
    revision INTEGER NOT NULL CHECK(revision > 0),
    status TEXT NOT NULL CHECK(status IN ('ready','deleting','delete_uncertain')),
    error TEXT, created_at INTEGER NOT NULL, updated_at INTEGER NOT NULL,
    mode TEXT NOT NULL DEFAULT 'config' CHECK(mode IN ('config','ask','auto_review','full_access')),
    native_permission_defaults TEXT CHECK(native_permission_defaults IS NULL OR
        (json_valid(native_permission_defaults) AND json_type(native_permission_defaults) = 'object')),
    context_used_tokens INTEGER CHECK(context_used_tokens IS NULL OR context_used_tokens >= 0)
)""",
    """CREATE TABLE code_runs_new(
    session_id TEXT NOT NULL REFERENCES code_sessions_new(id) ON DELETE CASCADE,
    id TEXT NOT NULL, ordinal INTEGER NOT NULL CHECK(ordinal > 0), text TEXT NOT NULL,
    model TEXT NOT NULL, reasoning_effort TEXT,
    status TEXT NOT NULL CHECK(status IN ('preparing','running','stopping','completed','interrupted','failed')),
    submission_started INTEGER NOT NULL CHECK(submission_started IN (0,1)), native_turn_id TEXT,
    stop_requested INTEGER NOT NULL CHECK(stop_requested IN (0,1)), error TEXT,
    error_details TEXT NOT NULL, created_at INTEGER NOT NULL, finished_at INTEGER,
    mode TEXT NOT NULL DEFAULT 'config' CHECK(mode IN ('config','ask','auto_review','full_access')),
    PRIMARY KEY(session_id,id), UNIQUE(session_id,ordinal), UNIQUE(session_id,native_turn_id)
)""",
    """CREATE TABLE code_items_new(
    session_id TEXT NOT NULL REFERENCES code_sessions_new(id) ON DELETE CASCADE, id TEXT NOT NULL,
    run_id TEXT NOT NULL, sequence INTEGER NOT NULL CHECK(sequence > 0), native_turn_id TEXT,
    native_item_id TEXT, kind TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL,
    detail TEXT NOT NULL, complete INTEGER NOT NULL CHECK(complete IN (0,1)), raw TEXT NOT NULL,
    PRIMARY KEY(session_id,id),
    FOREIGN KEY(session_id,run_id) REFERENCES code_runs_new(session_id,id) ON DELETE CASCADE,
    UNIQUE(session_id,sequence), UNIQUE(session_id,native_turn_id,native_item_id)
)""",
    """CREATE TABLE code_prompts_new(
    session_id TEXT NOT NULL REFERENCES code_sessions_new(id) ON DELETE CASCADE, id TEXT NOT NULL,
    generation TEXT NOT NULL, request_id TEXT NOT NULL, native_turn_id TEXT, native_item_id TEXT,
    kind TEXT NOT NULL, form TEXT NOT NULL, raw TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('pending','answering','resolved','expired')),
    response_id TEXT, error TEXT, PRIMARY KEY(session_id,id),
    UNIQUE(session_id,generation,request_id), UNIQUE(session_id,response_id),
    FOREIGN KEY(session_id,id) REFERENCES code_items_new(session_id,id) ON DELETE CASCADE
)""",
)


def upgrade(connection: sqlite3.Connection) -> None:
    for statement in _TABLES:
        _ = connection.execute(statement)
    for table in ("code_sessions", "code_runs", "code_items", "code_prompts"):
        _ = connection.execute(f"INSERT INTO {table}_new SELECT * FROM {table}")
    for table in ("code_prompts", "code_items", "code_runs", "code_sessions"):
        _ = connection.execute(f"DROP TABLE {table}")
    for table in ("code_sessions", "code_runs", "code_items", "code_prompts"):
        _ = connection.execute(f"ALTER TABLE {table}_new RENAME TO {table}")
    _ = connection.execute(
        "CREATE INDEX code_sessions_recent ON code_sessions(updated_at DESC, id DESC)"
    )
    _ = connection.execute(
        "CREATE UNIQUE INDEX code_one_active_run ON code_runs(session_id) "
        "WHERE status IN ('preparing','running','stopping')"
    )
    _ = connection.execute(
        "CREATE INDEX code_items_run ON code_items(session_id,run_id,sequence)"
    )
    _ = connection.execute(
        "CREATE INDEX code_prompts_active ON code_prompts(session_id,id) "
        "WHERE status IN ('pending','answering')"
    )
