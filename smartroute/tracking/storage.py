"""SQLite persistence for request records."""

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from smartroute.tracking.usage import RequestRecord, _utc_datetime


class SQLiteStorage:
    """Persist request metadata to a local SQLite database.

    Records are ordered by UTC timestamp and then request ID. Retention deletes
    records strictly older than the supplied timezone-aware cutoff.
    """

    def __init__(self, path: str | Path) -> None:
        if (
            not isinstance(path, (str, Path))
            or not str(path)
            or str(path) == ":memory:"
        ):
            raise ValueError("A persistent SQLite database path is required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_records (
                    request_id TEXT PRIMARY KEY NOT NULL,
                    timestamp TEXT NOT NULL,
                    task_type TEXT,
                    complexity_score REAL,
                    complexity_tier TEXT,
                    selected_model TEXT,
                    provider TEXT,
                    strategy TEXT,
                    estimated_cost REAL,
                    usage_based_cost REAL,
                    actual_cost REAL,
                    simulated_cost REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    latency_ms REAL NOT NULL,
                    success INTEGER NOT NULL CHECK (success IN (0, 1)),
                    fallback_count INTEGER NOT NULL,
                    error_type TEXT,
                    prompt TEXT
                )
                """
            )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(request_records)")
            }
            for name, definition in (
                ("attempts_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("total_estimated_cost", "REAL"),
                ("total_usage_based_cost", "REAL"),
                ("validation_status", "TEXT"),
            ):
                if name not in columns:
                    conn.execute(
                        f"ALTER TABLE request_records ADD COLUMN {name} {definition}"
                    )

    def record(self, record: RequestRecord) -> None:
        """Insert a validated record; duplicate request IDs raise IntegrityError."""
        if not isinstance(record, RequestRecord):
            raise TypeError("record must be a RequestRecord")
        validated = RequestRecord.model_validate(record.model_dump())
        data = validated.model_dump()
        data["timestamp"] = validated.timestamp.isoformat(timespec="microseconds")
        data["attempts_json"] = json.dumps(data.pop("attempts"))
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO request_records (
                    request_id, timestamp, task_type, complexity_score,
                    complexity_tier, selected_model, provider, strategy,
                    estimated_cost, usage_based_cost, actual_cost, simulated_cost,
                    input_tokens, output_tokens, latency_ms, success,
                    fallback_count, error_type, prompt, attempts_json,
                    total_estimated_cost, total_usage_based_cost, validation_status
                ) VALUES (
                    :request_id, :timestamp, :task_type, :complexity_score,
                    :complexity_tier, :selected_model, :provider, :strategy,
                    :estimated_cost, :usage_based_cost, :actual_cost, :simulated_cost,
                    :input_tokens, :output_tokens, :latency_ms, :success,
                    :fallback_count, :error_type, :prompt, :attempts_json,
                    :total_estimated_cost, :total_usage_based_cost, :validation_status
                )
                """,
                data,
            )

    def list_records(self) -> list[RequestRecord]:
        """Return all records ordered by timestamp and request ID."""
        with closing(sqlite3.connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM request_records ORDER BY timestamp, request_id"
            ).fetchall()
        records: list[RequestRecord] = []
        for row in rows:
            data = dict(row)
            data["attempts"] = json.loads(data.pop("attempts_json"))
            if data["success"] not in (0, 1):
                raise ValueError("Invalid stored success value")
            data["success"] = bool(data["success"])
            records.append(RequestRecord.model_validate(data))
        return records

    def prune_before(self, cutoff: datetime) -> int:
        """Delete records strictly before cutoff and return the number deleted."""
        timestamp = _utc_datetime(cutoff).isoformat(timespec="microseconds")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM request_records WHERE timestamp < ?", (timestamp,)
            )
            return cursor.rowcount
