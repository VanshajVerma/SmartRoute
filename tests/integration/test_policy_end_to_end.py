"""End-to-end quality-history and validation routing."""

from pathlib import Path

from smartroute import SmartRouter
from smartroute.config import load_config
from smartroute.tracking.history import QualityObservation, SQLiteQualityHistory

CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"


def test_quality_history_and_escalation_work_together(tmp_path: Path) -> None:
    config = load_config(CONFIG)
    config.router.objective = "quality"
    config.router.quality_history.enabled = True
    config.router.quality_history.database_path = str(tmp_path / "quality.db")
    config.router.validation.enabled = True
    config.logging.enabled = True
    config.logging.database_path = str(tmp_path / "requests.db")
    history = SQLiteQualityHistory(config.router.quality_history.database_path)
    history.record(
        QualityObservation(
            provider="mock",
            model_id="mock-balanced",
            task_type="general",
            quality=0.9,
            method="human",
        )
    )
    router = SmartRouter(config)
    messages = [{"role": "user", "content": "Hello."}]
    assert router.route(messages).selected_model == "balanced"
    scores = iter([0.2, 1.0])
    response = router.completion(messages, validator=lambda _: next(scores))

    assert [attempt.model for attempt in response.attempts] == ["balanced", "powerful"]
    assert response.model == "powerful"
    assert response.aggregate_usage.usage_based_cost is None
    record = router.usage_records()[0]
    assert record.validation_status == "passed"
    assert len(record.attempts) == 2
    assert record.total_estimated_cost == response.aggregate_usage.estimated_cost
    assert record.prompt is None


def test_routing_reads_history_while_an_evaluator_holds_the_write_lock(
    tmp_path: Path,
) -> None:
    import sqlite3
    import time

    config = load_config(CONFIG)
    config.router.quality_history.enabled = True
    config.router.quality_history.database_path = str(tmp_path / "quality.db")
    router = SmartRouter(config)
    messages = [{"role": "user", "content": "hello"}]
    router.route(messages)
    writer = sqlite3.connect(tmp_path / "quality.db", isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        start = time.perf_counter()
        router.route(messages)
        assert time.perf_counter() - start < 1
    finally:
        writer.execute("ROLLBACK")
        writer.close()
