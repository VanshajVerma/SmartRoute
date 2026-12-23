"""SQLite persistence for request records."""

import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from smartroute.tracking._sqlite import connect, initialize, prepare_database
from smartroute.tracking.usage import RequestRecord, _utc_datetime

logger = logging.getLogger(__name__)


class SQLiteStorage:
    """Persist request metadata to a local SQLite database.

    Records are ordered by UTC timestamp and then request ID. Retention deletes
    records strictly older than the supplied timezone-aware cutoff.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = prepare_database(path)
        initialize(
            self.path,
            [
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
                """,
                "CREATE INDEX IF NOT EXISTS request_records_timestamp "
                "ON request_records (timestamp)",
            ],
            table="request_records",
            columns={
                "attempts_json": "TEXT NOT NULL DEFAULT '[]'",
                "total_estimated_cost": "REAL",
                "total_usage_based_cost": "REAL",
                "validation_status": "TEXT",
            },
        )

    def record(self, record: RequestRecord) -> None:
        """Insert a validated record; duplicate request IDs raise IntegrityError."""
        if not isinstance(record, RequestRecord):
            raise TypeError("record must be a RequestRecord")
        validated = RequestRecord.model_validate(record.model_dump())
        data = validated.model_dump()
        data["timestamp"] = validated.timestamp.isoformat(timespec="microseconds")
        data["attempts_json"] = json.dumps(data.pop("attempts"))
        with closing(connect(self.path)) as conn, conn:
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

    def list_records(
        self, *, limit: int | None = None, offset: int = 0
    ) -> list[RequestRecord]:
        """Return records from oldest to newest, by timestamp and request ID.

        ``limit`` keeps only the newest records and ``offset`` skips that many of
        the newest first, so large histories can be read in pages. Rows that are
        no longer valid are skipped and counted in a warning, so a page can be
        shorter than ``limit`` before the end.
        """
        for name, value in (("limit", limit), ("offset", offset)):
            optional = name == "limit" and value is None
            if not optional and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")
        with closing(connect(self.path)) as conn:
            conn.row_factory = sqlite3.Row
            # A damaged text value must not make every other row unreadable.
            conn.text_factory = lambda raw: raw.decode("utf-8", "replace")
            rows = conn.execute(
                "SELECT * FROM request_records "
                "ORDER BY timestamp DESC, request_id DESC LIMIT ? OFFSET ?",
                (-1 if limit is None else limit, offset),
            ).fetchall()
        records: list[RequestRecord] = []
        for row in reversed(rows):
            data = dict(row)
            try:
                data["attempts"] = json.loads(data.pop("attempts_json"))
                data["success"] = bool(data["success"])
                records.append(RequestRecord.model_validate(data))
            except (ValueError, TypeError):
                continue
        if len(records) < len(rows):
            logger.warning(
                "Skipped %d unreadable request record(s)", len(rows) - len(records)
            )
        return records

    def prune_before(self, cutoff: datetime) -> int:
        """Delete records strictly before cutoff and return the number deleted."""
        timestamp = _utc_datetime(cutoff).isoformat(timespec="microseconds")
        with closing(connect(self.path)) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM request_records WHERE timestamp < ?", (timestamp,)
            )
            return cursor.rowcount
