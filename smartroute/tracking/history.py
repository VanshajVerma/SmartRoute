"""Explicit evaluator-derived quality observations, persisted independently."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from smartroute.tracking.usage import _utc_datetime

QualityMethod = Literal[
    "human", "rubric", "llm_judge", "exact_match", "schema", "code_tests"
]


class QualityObservation(BaseModel):
    """A supplied evaluation; identifiers must not contain secrets or content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    task_type: str = Field(min_length=1)
    quality: float = Field(ge=0, le=1, allow_inf_nan=False, strict=True)
    method: QualityMethod
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    observation_id: str = Field(default_factory=lambda: str(uuid4()), min_length=1)

    @field_validator("provider", "model_id", "task_type", "observation_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("identifier must not be blank")
        return value

    @field_validator("timestamp", mode="before")
    @classmethod
    def reject_numeric_timestamp(cls, value: object) -> object:
        if not isinstance(value, (datetime, str)):
            raise ValueError("A timezone-aware datetime is required")
        return value

    @field_validator("timestamp")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _utc_datetime(value)


@dataclass(frozen=True)
class QualitySummary:
    """Mean and provenance of explicitly recorded evaluations."""

    mean_quality: float
    sample_count: int
    methods: tuple[QualityMethod, ...]


class SQLiteQualityHistory:
    """Store evaluations in a persistent SQLite database, with no policy updates."""

    def __init__(self, path: str | Path) -> None:
        if (
            not isinstance(path, (str, Path))
            or not str(path)
            or str(path) == ":memory:"
            or str(path).startswith("file:")
        ):
            raise ValueError("A persistent SQLite database path is required")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS quality_observations (
                    observation_id TEXT PRIMARY KEY NOT NULL,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    quality REAL NOT NULL CHECK (quality >= 0 AND quality <= 1),
                    method TEXT NOT NULL CHECK (
                        method IN (
                            'human', 'rubric', 'llm_judge',
                            'exact_match', 'schema', 'code_tests'
                        )
                    ),
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS quality_observations_task_model
                ON quality_observations (task_type, provider, model_id)
                """
            )

    def record(self, observation: QualityObservation) -> None:
        """Insert an observation; duplicate IDs raise sqlite3.IntegrityError."""
        if not isinstance(observation, QualityObservation):
            raise TypeError("observation must be a QualityObservation")
        validated = QualityObservation.model_validate(observation.model_dump())
        data = validated.model_dump()
        data["timestamp"] = validated.timestamp.isoformat(timespec="microseconds")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO quality_observations (
                    observation_id, provider, model_id, task_type, quality,
                    method, timestamp
                ) VALUES (
                    :observation_id, :provider, :model_id, :task_type, :quality,
                    :method, :timestamp
                )
                """,
                data,
            )

    def lookup(self, task_type: str) -> dict[tuple[str, str], QualitySummary]:
        """Return task-specific means and distinct sorted evaluation methods."""
        if not isinstance(task_type, str):
            raise TypeError("task_type must be a string")
        if not task_type.strip():
            raise ValueError("task_type must not be blank")
        with closing(sqlite3.connect(self.path)) as conn:
            rows = conn.execute(
                """
                SELECT a.provider, a.model_id, a.mean_quality, a.sample_count,
                       m.method
                FROM (
                    SELECT provider, model_id, AVG(quality) AS mean_quality,
                           COUNT(*) AS sample_count
                    FROM quality_observations
                    WHERE task_type = ?
                    GROUP BY provider, model_id
                ) AS a
                JOIN (
                    SELECT DISTINCT provider, model_id, method
                    FROM quality_observations
                    WHERE task_type = ?
                ) AS m ON m.provider = a.provider AND m.model_id = a.model_id
                ORDER BY a.provider, a.model_id, m.method
                """,
                (task_type, task_type),
            )
            summaries: dict[tuple[str, str], QualitySummary] = {}
            for provider, model_id, mean, count, method in rows:
                key = (provider, model_id)
                previous = summaries.get(key)
                methods = () if previous is None else previous.methods
                summaries[key] = QualitySummary(
                    mean_quality=mean,
                    sample_count=count,
                    methods=(*methods, method),
                )
        return summaries

    def prune_before(self, cutoff: datetime) -> int:
        """Delete observations strictly older than the aware cutoff."""
        timestamp = _utc_datetime(cutoff).isoformat(timespec="microseconds")
        with closing(sqlite3.connect(self.path)) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM quality_observations WHERE timestamp < ?", (timestamp,)
            )
            return cursor.rowcount
