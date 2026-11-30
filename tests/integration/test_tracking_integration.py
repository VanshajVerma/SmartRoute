"""End-to-end tracking for successful and failed completions."""

import sqlite3
from pathlib import Path

import pytest

from smartroute import SmartRouter
from smartroute.config import load_config
from smartroute.providers.base import AuthenticationProviderError, ProviderResponse
from smartroute.providers.mock import MockProvider

EXAMPLE_CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"


def tracked_router(tmp_path: Path, provider: MockProvider | None = None) -> SmartRouter:
    config = load_config(EXAMPLE_CONFIG)
    config.logging.enabled = True
    config.logging.database_path = str(tmp_path / "records" / "usage.db")
    return SmartRouter(config, providers={"mock": provider} if provider else None)


def test_success_persists_without_prompt_and_survives_reopen(tmp_path: Path) -> None:
    router = tracked_router(tmp_path)
    result = router.completion([{"role": "user", "content": "private request"}])

    record = tracked_router(tmp_path).usage_records()[0]
    assert record.request_id == result.request_id
    assert record.success
    assert record.selected_model == result.model
    assert record.strategy == "complexity"
    assert result.routing.decision_metadata["objective"] == "balanced"
    assert record.estimated_cost == result.usage.estimated_cost
    assert record.actual_cost is None
    assert record.simulated_cost is None
    assert record.prompt is None
    with sqlite3.connect(router.config.logging.database_path) as connection:
        rows = list(connection.iterdump())
    assert "private request" not in "\n".join(rows)


def test_failed_execution_is_recorded_without_sensitive_error(tmp_path: Path) -> None:
    provider = MockProvider(error=AuthenticationProviderError("private credential"))
    router = tracked_router(tmp_path, provider)
    with pytest.raises(AuthenticationProviderError):
        router.completion([{"role": "user", "content": "private request"}])

    record = router.usage_records()[0]
    assert not record.success
    assert record.error_type == "AuthenticationProviderError"
    assert record.selected_model == "fast"
    assert record.prompt is None
    assert "private" not in record.model_dump_json()


def test_usage_based_cost_is_not_an_actual_invoice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def complete(*args: object, **kwargs: object) -> ProviderResponse:
        return ProviderResponse(
            content="done", input_tokens=12, output_tokens=3, latency_ms=1
        )

    monkeypatch.setattr(MockProvider, "completion", complete)
    router = tracked_router(tmp_path)
    result = router.completion([{"role": "user", "content": "Hello"}])
    record = router.usage_records()[0]
    assert result.usage.usage_based_cost == pytest.approx(0.0000018)
    assert record.usage_based_cost == result.usage.usage_based_cost
    assert record.actual_cost is None


def test_success_during_handled_exception_has_no_error(tmp_path: Path) -> None:
    router = tracked_router(tmp_path)
    try:
        raise RuntimeError("unrelated")
    except RuntimeError:
        router.completion([{"role": "user", "content": "Hello"}])
    assert router.usage_records()[0].error_type is None


def test_prompt_logging_is_explicit_opt_in(tmp_path: Path) -> None:
    router = tracked_router(tmp_path)
    router.config.logging.log_prompts = True
    router.completion([{"role": "user", "content": "permitted prompt"}])
    assert "permitted prompt" in (router.usage_records()[0].prompt or "")


def test_invalid_input_is_recorded_as_a_failure(tmp_path: Path) -> None:
    router = tracked_router(tmp_path)
    with pytest.raises(ValueError, match="messages must not be empty"):
        router.completion([])
    record = router.usage_records()[0]
    assert not record.success
    assert record.error_type == "ValueError"
    assert record.selected_model is None


def test_dry_run_never_creates_database(tmp_path: Path) -> None:
    router = tracked_router(tmp_path)
    router.route([{"role": "user", "content": "Hello"}])
    assert not Path(router.config.logging.database_path).exists()


def test_record_failure_never_replaces_response_or_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from smartroute.tracking.storage import SQLiteStorage

    def locked(*args: object, **kwargs: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(SQLiteStorage, "record", locked)
    result = tracked_router(tmp_path).completion([{"role": "user", "content": "hi"}])
    assert result.content
    assert "OperationalError" in caplog.text and "locked" not in caplog.text
    provider = MockProvider(error=AuthenticationProviderError("denied"))
    with pytest.raises(AuthenticationProviderError):
        tracked_router(tmp_path, provider).completion(
            [{"role": "user", "content": "hi"}]
        )
