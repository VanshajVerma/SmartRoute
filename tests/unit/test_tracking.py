"""Tests for request persistence, privacy and usage cost estimation."""

import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from smartroute.models import ModelMetadata
from smartroute.tracking import RequestRecord, SQLiteStorage, estimate_usage_cost

UTC = timezone.utc
NOW = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)


def make_record(**overrides: object) -> RequestRecord:
    data: dict[str, object] = {
        "request_id": "request-1",
        "timestamp": NOW,
        "latency_ms": 23.5,
        "success": True,
        "fallback_count": 0,
    }
    data.update(overrides)
    return RequestRecord.model_validate(data)


def make_model() -> ModelMetadata:
    return ModelMetadata(
        name="model",
        provider="provider",
        model="model-id",
        tier="medium",
        input_price_per_million=2.0,
        output_price_per_million=4.0,
        context_window=4096,
    )


def test_persistence_failure_nulls_and_costs_are_distinct(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "tracking.db"
    storage = SQLiteStorage(path)
    failed = make_record(
        request_id="failed",
        success=False,
        fallback_count=2,
        error_type="ProviderError",
        estimated_cost=0.1,
        usage_based_cost=0.2,
        actual_cost=None,
        simulated_cost=0.3,
    )
    succeeded = make_record(
        request_id="success",
        timestamp=NOW - timedelta(seconds=1),
        actual_cost=0.4,
        input_tokens=100,
        output_tokens=20,
    )
    storage.record(failed)
    storage.record(succeeded)

    reopened = SQLiteStorage(str(path))
    records = reopened.list_records()
    assert records == [succeeded, failed]
    assert records[1].success is False
    assert records[1].selected_model is None
    assert records[1].input_tokens is None
    assert records[1].actual_cost is None
    assert (
        records[1].estimated_cost,
        records[1].usage_based_cost,
        records[1].simulated_cost,
    ) == (0.1, 0.2, 0.3)
    with pytest.raises(sqlite3.IntegrityError):
        reopened.record(failed)


def test_privacy_default_and_explicit_prompt(tmp_path: Path) -> None:
    path = tmp_path / "tracking.db"
    storage = SQLiteStorage(path)
    storage.record(make_record())
    prompt = "Explicit prompt'; DROP TABLE request_records; --"
    storage.record(make_record(request_id="opt-in", prompt=prompt))
    records = storage.list_records()
    assert [record.prompt for record in records] == [prompt, None]
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT request_id, prompt FROM request_records ORDER BY request_id"
        ).fetchall()
    assert rows == [("opt-in", prompt), ("request-1", None)]
    with pytest.raises(ValidationError):
        make_record(api_key="secret", exception_message="secret")
    with pytest.raises(ValidationError):
        make_record(error_type="Error with private exception message")


def test_retention_utc_order_and_boundary(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "tracking.db")
    offset = timezone(timedelta(hours=5, minutes=30))
    storage.record(
        make_record(request_id="before", timestamp=NOW - timedelta(microseconds=1))
    )
    storage.record(make_record(request_id="z", timestamp=NOW.astimezone(offset)))
    storage.record(make_record(request_id="a", timestamp=NOW))
    storage.record(
        make_record(request_id="after", timestamp=NOW + timedelta(microseconds=1))
    )
    assert [r.request_id for r in storage.list_records()] == [
        "before",
        "a",
        "z",
        "after",
    ]
    assert all(r.timestamp.tzinfo == UTC for r in storage.list_records())
    assert storage.prune_before(NOW.astimezone(offset)) == 1
    assert storage.prune_before(NOW) == 0
    assert [r.request_id for r in storage.list_records()] == ["a", "z", "after"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timestamp", datetime(2026, 1, 2)),
        ("timestamp", "not a date"),
        ("timestamp", 0),
        ("request_id", ""),
        ("complexity_score", 1.1),
        ("complexity_score", math.nan),
        ("latency_ms", -1),
        ("latency_ms", math.inf),
        ("latency_ms", True),
        ("estimated_cost", -1),
        ("usage_based_cost", math.nan),
        ("actual_cost", -1),
        ("simulated_cost", math.inf),
        ("input_tokens", -1),
        ("input_tokens", 2**63),
        ("output_tokens", True),
        ("fallback_count", -1),
        ("fallback_count", 1.5),
        ("success", "false"),
    ],
)
def test_invalid_record_values(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        make_record(**{field: value})


def test_invalid_cutoff_and_mutated_record_are_rejected(tmp_path: Path) -> None:
    storage = SQLiteStorage(tmp_path / "tracking.db")
    storage.record(make_record())
    with pytest.raises(ValueError, match="timezone-aware"):
        storage.prune_before(datetime(2026, 1, 2))
    with pytest.raises(ValueError, match="timezone-aware"):
        storage.prune_before("2026-01-02")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        storage.record(make_record().model_copy(update={"latency_ms": -1}))
    assert len(storage.list_records()) == 1


def test_usage_cost_uses_configured_prices_and_unknown_counts() -> None:
    model = make_model()
    assert estimate_usage_cost(model, 1000, 500) == pytest.approx(0.004)
    assert estimate_usage_cost(model, 0, 0) == 0
    assert estimate_usage_cost(model, None, 10) is None
    assert estimate_usage_cost(model, 10, None) is None
    assert estimate_usage_cost(model, None, None) is None
    with pytest.raises(ValueError):
        estimate_usage_cost(model, -1, None)
    with pytest.raises(ValueError):
        estimate_usage_cost(model, True, 0)
    with pytest.raises(ValueError):
        estimate_usage_cost(model, 10**400, 0)


def _open_storage(path: str) -> None:
    SQLiteStorage(path)


def test_concurrent_migration_of_legacy_database(tmp_path: Path) -> None:
    import multiprocessing

    for round_number in range(5):
        path = tmp_path / f"legacy-{round_number}.db"
        with sqlite3.connect(path) as conn:
            conn.execute(
                "CREATE TABLE request_records (request_id TEXT PRIMARY KEY NOT NULL, "
                "timestamp TEXT NOT NULL, task_type TEXT, complexity_score REAL, "
                "complexity_tier TEXT, selected_model TEXT, provider TEXT, "
                "strategy TEXT, estimated_cost REAL, usage_based_cost REAL, "
                "actual_cost REAL, simulated_cost REAL, input_tokens INTEGER, "
                "output_tokens INTEGER, latency_ms REAL NOT NULL, success INTEGER "
                "NOT NULL, fallback_count INTEGER NOT NULL, error_type TEXT, "
                "prompt TEXT)"
            )
        with multiprocessing.get_context("spawn").Pool(6) as pool:
            pool.map(_open_storage, [str(path)] * 6)
        storage = SQLiteStorage(path)
        storage.record(make_record())
        assert storage.list_records()[0].request_id == "request-1"


def test_database_is_private_and_home_is_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    storage = SQLiteStorage("~/logs/requests.db")
    assert storage.path == tmp_path / "logs/requests.db"
    assert storage.path.stat().st_mode & 0o777 == 0o600
    assert storage.path.parent.stat().st_mode & 0o777 == 0o700


def test_records_are_paged_and_unreadable_rows_are_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "paged.db"
    storage = SQLiteStorage(path)
    for day in range(1, 6):
        storage.record(
            RequestRecord(
                request_id=f"r{day}",
                timestamp=datetime(2026, 1, day, tzinfo=UTC),
                latency_ms=1.0,
                success=True,
                fallback_count=0,
            )
        )

    def ids(**page: int) -> list[str]:
        return [record.request_id for record in storage.list_records(**page)]

    assert ids(limit=2) == ["r4", "r5"]
    assert ids(limit=2, offset=2) == ["r2", "r3"]
    assert ids(limit=0) == [] and ids(offset=4) == ["r1"]
    with pytest.raises(ValueError, match="limit"):
        ids(limit=-1)
    with pytest.raises(ValueError, match="offset"):
        ids(offset=None)  # type: ignore[arg-type]
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE request_records SET attempts_json = '{' WHERE request_id = 'r2'"
        )
        conn.execute(
            "UPDATE request_records SET timestamp = 'bad' WHERE request_id = 'r3'"
        )
        conn.execute(
            "UPDATE request_records SET timestamp = CAST(x'ff' AS TEXT) "
            "WHERE request_id = 'r4'"
        )
    assert ids() == ["r1", "r5"]
    assert "Skipped 3" in caplog.text
