"""Tests for explicitly supplied, privacy-conscious quality history."""

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from smartroute.tracking.history import (
    QualityObservation,
    QualitySummary,
    SQLiteQualityHistory,
)

UTC = timezone.utc
NOW = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)


def observation(**overrides: object) -> QualityObservation:
    data: dict[str, object] = {
        "provider": "provider-a",
        "model_id": "model-v1",
        "task_type": "reasoning",
        "quality": 0.5,
        "method": "human",
        "timestamp": NOW,
    }
    data.update(overrides)
    return QualityObservation.model_validate(data)


def test_persistence_identity_averages_and_provenance(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "history.sqlite"
    history = SQLiteQualityHistory(path)
    for item in [
        observation(quality=0.0, method="rubric"),
        observation(quality=0.5, method="human"),
        observation(quality=1.0, method="rubric"),
        observation(provider="provider-b", quality=0.25, method="llm_judge"),
        observation(model_id="model-v2", quality=0.75, method="code_tests"),
        observation(task_type="classification", quality=1.0, method="exact_match"),
        observation(task_type="extraction", quality=0.0, method="schema"),
    ]:
        history.record(item)

    reopened = SQLiteQualityHistory(str(path))
    result = reopened.lookup("reasoning")
    assert result == {
        ("provider-a", "model-v1"): QualitySummary(
            mean_quality=0.5, sample_count=3, methods=("human", "rubric")
        ),
        ("provider-b", "model-v1"): QualitySummary(
            mean_quality=0.25, sample_count=1, methods=("llm_judge",)
        ),
        ("provider-a", "model-v2"): QualitySummary(
            mean_quality=0.75, sample_count=1, methods=("code_tests",)
        ),
    }
    assert reopened.lookup("classification") == {
        ("provider-a", "model-v1"): QualitySummary(1.0, 1, ("exact_match",))
    }
    assert reopened.lookup("extraction") == {
        ("provider-a", "model-v1"): QualitySummary(0.0, 1, ("schema",))
    }
    assert reopened.lookup("unknown") == {}
    with pytest.raises(ValueError, match="blank"):
        reopened.lookup(" ")


def test_defaults_and_utc_normalization(tmp_path: Path) -> None:
    first = QualityObservation(
        provider="provider",
        model_id="model",
        task_type="task",
        quality=1,
        method="human",
    )
    second = QualityObservation(
        provider="provider",
        model_id="model",
        task_type="task",
        quality=0,
        method="human",
    )
    assert first.timestamp.tzinfo == UTC
    assert UUID(first.observation_id) != UUID(second.observation_id)
    offset = timezone(timedelta(hours=5, minutes=30))
    item = observation(timestamp=NOW.astimezone(offset))
    assert item.timestamp == NOW
    assert item.timestamp.tzinfo == UTC

    path = tmp_path / "history.db"
    SQLiteQualityHistory(path).record(item)
    with sqlite3.connect(path) as conn:
        timestamp = conn.execute(
            "SELECT timestamp FROM quality_observations"
        ).fetchone()[0]
    assert timestamp == "2026-01-02T12:00:00.000000+00:00"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("quality", -0.01),
        ("quality", 1.01),
        ("quality", math.nan),
        ("quality", math.inf),
        ("quality", -math.inf),
        ("quality", True),
        ("quality", "0.5"),
        ("timestamp", datetime(2026, 1, 2)),
        ("timestamp", "2026-01-02T12:00:00"),
        ("timestamp", "invalid"),
        ("timestamp", 0),
        ("method", "inferred_from_tier"),
        ("provider", ""),
        ("provider", " "),
        ("model_id", ""),
        ("task_type", ""),
        ("observation_id", ""),
    ],
)
def test_invalid_observations(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        observation(**{field: value})


def test_duplicate_ids_and_bypassed_validation_are_rejected(tmp_path: Path) -> None:
    history = SQLiteQualityHistory(tmp_path / "history.db")
    item = observation(observation_id="same-id")
    history.record(item)
    with pytest.raises(sqlite3.IntegrityError):
        history.record(item)
    with pytest.raises(ValidationError):
        history.record(item.model_copy(update={"quality": math.nan}))
    with pytest.raises(TypeError):
        history.record({})  # type: ignore[arg-type]
    assert history.lookup("reasoning")[("provider-a", "model-v1")].sample_count == 1


@pytest.mark.parametrize("field", ["prompt", "response", "api_key", "credentials"])
def test_private_extra_fields_forbidden(field: str) -> None:
    with pytest.raises(ValidationError):
        observation(**{field: "secret"})


def test_schema_and_shared_database_contain_only_quality_metadata(
    tmp_path: Path,
) -> None:
    path = tmp_path / "shared.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE request_records (request_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO request_records VALUES (?)", ("existing",))
    history = SQLiteQualityHistory(path)
    item = observation(task_type="task'; DROP TABLE request_records; --")
    history.record(item)
    assert (
        history.lookup(item.task_type)[("provider-a", "model-v1")].mean_quality == 0.5
    )
    assert history.lookup("other") == {}
    with sqlite3.connect(path) as conn:
        columns = [
            row[1] for row in conn.execute("PRAGMA table_info(quality_observations)")
        ]
        rows = conn.execute("SELECT * FROM quality_observations").fetchall()
        request_rows = conn.execute("SELECT * FROM request_records").fetchall()
    assert columns == [
        "observation_id",
        "provider",
        "model_id",
        "task_type",
        "quality",
        "method",
        "timestamp",
    ]
    assert rows == [
        (
            item.observation_id,
            item.provider,
            item.model_id,
            item.task_type,
            item.quality,
            item.method,
            "2026-01-02T12:00:00.000000+00:00",
        )
    ]
    assert request_rows == [("existing",)]


def test_retention_utc_boundary_is_explicit_and_independent(tmp_path: Path) -> None:
    path = tmp_path / "history.db"
    history = SQLiteQualityHistory(path)
    before = observation(timestamp=NOW - timedelta(microseconds=1))
    boundary = observation(timestamp=NOW)
    after = observation(timestamp=NOW + timedelta(microseconds=1))
    for item in (before, boundary, after):
        history.record(item)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE request_records (request_id TEXT PRIMARY KEY)")
        conn.execute("INSERT INTO request_records VALUES ('keep')")
    with pytest.raises(ValueError, match="timezone-aware"):
        history.prune_before(datetime(2026, 1, 2))
    with pytest.raises(ValueError, match="timezone-aware"):
        history.prune_before("2026-01-02")  # type: ignore[arg-type]
    assert history.lookup("reasoning")[("provider-a", "model-v1")].sample_count == 3
    offset = timezone(timedelta(hours=-7))
    assert history.prune_before(NOW.astimezone(offset)) == 1
    assert history.prune_before(NOW) == 0
    assert history.lookup("reasoning")[("provider-a", "model-v1")].sample_count == 2
    with sqlite3.connect(path) as conn:
        ids = {
            row[0]
            for row in conn.execute("SELECT observation_id FROM quality_observations")
        }
        assert conn.execute("SELECT * FROM request_records").fetchall() == [("keep",)]
    assert ids == {boundary.observation_id, after.observation_id}


@pytest.mark.parametrize("path", ["", ":memory:", "file::memory:?cache=shared"])
def test_nonpersistent_database_paths_are_rejected(path: str) -> None:
    with pytest.raises(ValueError, match="persistent"):
        SQLiteQualityHistory(path)


def test_storage_errors_are_not_silently_ignored(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        SQLiteQualityHistory(tmp_path)
