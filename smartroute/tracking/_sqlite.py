"""Shared SQLite connection settings for local tracking databases."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path

_BUSY_TIMEOUT_SECONDS = 30.0


def prepare_database(path: str | Path) -> Path:
    """Expand ``~`` and create a private database file and parent directory."""
    if not isinstance(path, (str, Path)) or not str(path) or str(path) == ":memory:":
        raise ValueError("A persistent SQLite database path is required")
    resolved = Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Records may contain prompts when prompt logging is enabled.
    if not resolved.exists():
        os.close(os.open(resolved, os.O_CREAT | os.O_RDWR, 0o600))
    return resolved


def connect(path: Path) -> sqlite3.Connection:
    """Open a connection that waits for concurrent writers instead of failing."""
    return sqlite3.connect(path, timeout=_BUSY_TIMEOUT_SECONDS)


def initialize(
    path: Path,
    statements: list[str],
    *,
    table: str,
    columns: dict[str, str] | None = None,
) -> None:
    """Create the schema and add missing columns while holding the write lock."""
    with closing(
        sqlite3.connect(path, timeout=_BUSY_TIMEOUT_SECONDS, isolation_level=None)
    ) as conn:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            # Another process holds the database; WAL persists once any opener sets it.
            pass
        conn.execute("BEGIN IMMEDIATE")
        try:
            for statement in statements:
                conn.execute(statement)
            existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            for name, definition in (columns or {}).items():
                if name not in existing:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {definition}")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
