"""Offline validation, escalation, budget and accounting contracts."""

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from smartroute import SmartRouter
from smartroute.config import load_config
from smartroute.core import router as router_module
from smartroute.exceptions import ConfigurationError, ValidationFailedError
from smartroute.models import ModelRegistry
from smartroute.providers.base import (
    AuthenticationProviderError,
    BaseProvider,
    InvalidRequestProviderError,
    ProviderResponse,
    RecoverableProviderError,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"
MESSAGES = [{"role": "user", "content": "Hello"}]


class Scripted(BaseProvider):
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def supports_model(self, model):
        return model.provider == "mock"

    def completion(self, model, messages, **kwargs):
        self.calls.append(model.name)
        value = self.outcomes.pop(0)
        if isinstance(value, Exception):
            raise value
        return ProviderResponse(
            content=value, input_tokens=12, output_tokens=3, latency_ms=5
        )


def setup_router(tmp_path, outcomes):
    provider = Scripted(outcomes)
    config = load_config(CONFIG)
    config.logging.enabled = True
    config.logging.database_path = str(tmp_path / "records.db")
    return SmartRouter(config, providers={"mock": provider}), provider


def test_opt_in_and_missing_callback(tmp_path):
    router, provider = setup_router(tmp_path, ["ok"])
    result = router.completion(MESSAGES)
    assert result.attempts[0].validation_status == "not_validated"
    assert result.aggregate_usage.input_tokens == 12
    with pytest.raises(ConfigurationError, match="not enabled"):
        router.completion(MESSAGES, validator=lambda _: 1)
    router.config.router.validation.enabled = True
    with pytest.raises(ConfigurationError, match="requires"):
        router.completion(MESSAGES)
    assert provider.calls == ["fast"]


def test_escalation_threshold_accounting_and_persistence(tmp_path):
    router, provider = setup_router(tmp_path, ["bad", "good"])
    router.config.router.validation.enabled = True
    router.config.router.validation.threshold = 0.8
    result = router.completion(
        MESSAGES, validator=lambda text: 0.8 if text == "good" else 0.79
    )
    assert provider.calls == ["fast", "balanced"]
    assert [a.validation_status for a in result.attempts] == ["failed", "passed"]
    assert [a.trigger for a in result.attempts] == ["initial", "validation"]
    assert result.aggregate_usage.total_tokens == 30
    assert result.aggregate_usage.usage_based_cost == pytest.approx(
        sum(a.usage_based_cost for a in result.attempts)
    )
    assert result.aggregate_usage.actual_cost is None
    record = router.usage_records()[0]
    assert record.input_tokens == 24 and record.output_tokens == 6
    assert record.total_estimated_cost == pytest.approx(
        sum(a.estimated_cost for a in result.attempts)
    )
    assert record.total_usage_based_cost == result.aggregate_usage.usage_based_cost
    assert record.fallback_count == 0
    assert record.attempts == result.attempts
    assert record.validation_status == "passed"
    data = (tmp_path / "records.db").read_bytes()
    assert b"Hello" not in data and b"bad" not in data and b"good" not in data


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, True, None])
def test_invalid_validator_result_is_explicit_and_persisted(tmp_path, value):
    router, provider = setup_router(tmp_path, ["private-output"])
    router.config.router.validation.enabled = True
    with pytest.raises(ValueError, match="finite score"):
        router.completion(MESSAGES, validator=lambda _: value)
    assert provider.calls == ["fast"]
    record = router.usage_records()[0]
    assert record.validation_status == "error"
    assert record.input_tokens == 12 and record.usage_based_cost is not None
    assert record.attempts[0].estimated_cost is not None
    assert b"private-output" not in (tmp_path / "records.db").read_bytes()


def test_validator_exception_propagates_with_usage(tmp_path):
    router, provider = setup_router(tmp_path, ["private-output"])
    router.config.router.validation.enabled = True

    def validate(_):
        raise RuntimeError("private-error")

    with pytest.raises(RuntimeError, match="private-error"):
        router.completion(MESSAGES, validator=validate)
    assert provider.calls == ["fast"]
    record = router.usage_records()[0]
    assert record.validation_status == "error" and record.error_type == "RuntimeError"
    assert record.total_usage_based_cost is not None
    contents = (tmp_path / "records.db").read_bytes()
    assert b"private-error" not in contents and b"private-output" not in contents


def test_no_stronger_and_max_attempts_fail_explicitly(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.validation.enabled = True
    with pytest.raises(ValidationFailedError) as error:
        router.completion(MESSAGES, model_override="powerful", validator=lambda _: 0)
    assert provider.calls == ["powerful"]
    assert error.value.attempts[0].validation_score == 0
    assert router.usage_records()[0].success is False
    router.config.router.validation.max_attempts = 1
    provider.outcomes.append("bad")
    with pytest.raises(ValidationFailedError, match="threshold"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["powerful", "fast"]


def test_repeated_failed_validations_do_not_return_success(tmp_path):
    router, provider = setup_router(tmp_path, ["one", "two", "three"])
    router.config.router.validation.enabled = True
    router.config.router.validation.max_attempts = 3
    scores = {"one": 0.1, "two": 0.3, "three": 0.2}
    with pytest.raises(ValidationFailedError) as error:
        router.completion(MESSAGES, validator=scores.__getitem__)
    assert error.value.content == "two"
    assert "two" not in str(error.value)
    assert provider.calls == ["fast", "balanced", "powerful"]
    assert len(error.value.attempts) == 3
    record = router.usage_records()[0]
    assert not record.success
    assert record.validation_status == "failed"
    assert record.input_tokens == 36
    assert [a.validation_score for a in record.attempts] == [0.1, 0.3, 0.2]


def test_override_and_provider_constraints_remain_hard(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.constraints.allowed_providers = []
    with pytest.raises(ValueError, match="eligible"):
        router.completion(MESSAGES, model_override="fast")
    assert not provider.calls
    router.config.router.constraints.allowed_providers = ["mock"]
    router.config.router.constraints.max_latency_ms = 1
    with pytest.raises(ValueError, match="eligible"):
        router.route(MESSAGES, model_override="fast")


def test_override_is_not_bypassed_on_recoverable_failure(tmp_path):
    router, provider = setup_router(
        tmp_path, [RecoverableProviderError("temporary"), "unused"]
    )
    router.config.router.fallback.enabled = True
    router.config.router.fallback.max_attempts = 3
    with pytest.raises(RecoverableProviderError, match="temporary"):
        router.completion(MESSAGES, model_override="fast")
    assert provider.calls == ["fast"]
    record = router.usage_records()[0]
    assert len(record.attempts) == 1
    assert record.attempts[0].model == "fast"
    assert record.fallback_count == 0


def test_override_cannot_be_bypassed_by_validation_escalation(tmp_path):
    router, provider = setup_router(tmp_path, ["bad", "unused"])
    router.config.router.validation.enabled = True
    with pytest.raises(ValidationFailedError, match="override"):
        router.completion(MESSAGES, model_override="fast", validator=lambda _: 0)
    assert provider.calls == ["fast"]
    record = router.usage_records()[0]
    assert not record.success
    assert record.validation_status == "failed"
    assert record.attempts[0].input_tokens == 12


def test_escalation_respects_provider_and_latency_constraints(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.validation.enabled = True
    router.config.router.constraints.allowed_providers = ["mock"]
    router.config.router.constraints.max_latency_ms = 100
    fast, balanced, powerful = router.registry.models
    router.registry = ModelRegistry(
        [
            fast.model_copy(update={"latency_ms": 10}),
            balanced.model_copy(update={"provider": "forbidden", "latency_ms": 10}),
            powerful.model_copy(update={"latency_ms": 101}),
        ]
    )
    with pytest.raises(ValidationFailedError, match="stronger"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast"]


def test_escalation_uses_request_policy_snapshot(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.validation.enabled = True
    router.config.router.max_total_attempts = 1

    def validate(_):
        router.config.router.max_total_attempts = 10
        router.config.router.validation.max_attempts = 10
        return 0

    with pytest.raises(ValidationFailedError, match="threshold"):
        router.completion(MESSAGES, validator=validate)
    assert provider.calls == ["fast"]


def test_alias_of_same_model_is_not_a_stronger_retry(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.validation.enabled = True
    fast, balanced, _ = router.registry.models
    router.registry = ModelRegistry(
        [fast, balanced.model_copy(update={"model_id": fast.model_id})]
    )
    with pytest.raises(ValidationFailedError, match="stronger"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast"]


@pytest.mark.parametrize(
    "error", [AuthenticationProviderError, InvalidRequestProviderError]
)
def test_auth_and_invalid_never_retry(tmp_path, error):
    router, provider = setup_router(tmp_path, [error("secret")])
    router.config.router.validation.enabled = True
    router.config.router.fallback.enabled = True
    router.config.router.fallback.max_attempts = 3
    with pytest.raises(error):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast"]
    record = router.usage_records()[0]
    assert record.attempts[0].error_type == error.__name__
    assert record.total_usage_based_cost is None


def test_fallback_and_escalation_share_total_estimate_budget(tmp_path):
    router, provider = setup_router(
        tmp_path, [RecoverableProviderError("private"), "bad", "unused"]
    )
    router.config.router.validation.enabled = True
    router.config.router.fallback.enabled = True
    router.config.router.fallback.max_attempts = 3
    router.config.router.constraints.max_cost_per_request = 0.0011
    with pytest.raises(ValidationFailedError, match="stronger"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast", "balanced"]
    record = router.usage_records()[0]
    assert [a.trigger for a in record.attempts] == ["initial", "fallback"]
    assert record.fallback_count == 1
    assert record.total_estimated_cost == pytest.approx(
        sum(a.estimated_cost for a in record.attempts)
    )
    assert record.total_usage_based_cost is None and record.input_tokens is None
    assert record.attempts[1].usage_based_cost is not None


def test_fallback_budget_reserves_failed_estimate(tmp_path):
    router, provider = setup_router(
        tmp_path, [RecoverableProviderError("temporary"), "unused"]
    )
    router.config.router.fallback.enabled = True
    router.config.router.fallback.max_attempts = 2
    router.config.router.constraints.max_cost_per_request = 0.00027
    with pytest.raises(RecoverableProviderError):
        router.completion(MESSAGES)
    assert provider.calls == ["fast"]
    assert len(router.usage_records()[0].attempts) == 1


def test_escalation_budget_and_total_attempt_limit(tmp_path):
    router, provider = setup_router(tmp_path, ["bad"])
    router.config.router.validation.enabled = True
    router.config.router.constraints.max_cost_per_request = 0.00027
    with pytest.raises(ValidationFailedError, match="stronger"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast"]
    router.config.router.constraints.max_cost_per_request = None
    router.config.router.max_total_attempts = 1
    provider.outcomes.append("bad")
    with pytest.raises(ValidationFailedError, match="threshold"):
        router.completion(MESSAGES, validator=lambda _: 0)
    assert provider.calls == ["fast", "fast"]


def test_missing_failed_call_usage_is_not_aggregate_cost(tmp_path):
    router, _ = setup_router(tmp_path, [RecoverableProviderError("temporary"), "ok"])
    router.config.router.fallback.enabled = True
    router.config.router.fallback.max_attempts = 2
    result = router.completion(MESSAGES)
    assert result.usage.input_tokens == 12
    assert result.aggregate_usage.input_tokens is None
    assert result.aggregate_usage.usage_based_cost is None
    assert result.aggregate_usage.actual_cost is None
    record = router.usage_records()[0]
    assert record.usage_based_cost is None and record.total_usage_based_cost is None
    assert record.attempts[1].usage_based_cost is not None


def test_deadline_after_validation_prevents_another_call(tmp_path, monkeypatch):
    router, provider = setup_router(tmp_path, ["bad", "unused"])
    router.config.router.validation.enabled = True
    times = iter([0.0, 0.0, 0.1, 31.0, 31.0])
    monkeypatch.setattr(
        router_module, "time", SimpleNamespace(monotonic=lambda: next(times))
    )
    with pytest.raises(ValidationFailedError, match="deadline") as error:
        router.completion(MESSAGES, validator=lambda _: 0)
    assert error.value.content == "bad"
    assert provider.calls == ["fast"]
    assert router.usage_records()[0].attempts[0].input_tokens == 12


def test_sqlite_migrates_existing_records(tmp_path):
    from smartroute.tracking.storage import SQLiteStorage

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute("""CREATE TABLE request_records (
            request_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, task_type TEXT,
            complexity_score REAL, complexity_tier TEXT, selected_model TEXT,
            provider TEXT, strategy TEXT, estimated_cost REAL, usage_based_cost REAL,
            actual_cost REAL, simulated_cost REAL, input_tokens INTEGER,
            output_tokens INTEGER, latency_ms REAL NOT NULL, success INTEGER NOT NULL,
            fallback_count INTEGER NOT NULL, error_type TEXT, prompt TEXT)""")
        conn.execute("""INSERT INTO request_records
            (request_id, timestamp, latency_ms, success, fallback_count)
            VALUES ('old', '2025-01-01T00:00:00+00:00', 1.0, 1, 0)""")
    storage = SQLiteStorage(path)
    record = storage.list_records()[0]
    assert record.request_id == "old" and record.attempts == []
    assert record.total_estimated_cost is None
    assert SQLiteStorage(path).list_records() == [record]


@pytest.mark.parametrize(
    "failure", [RecoverableProviderError, AuthenticationProviderError]
)
def test_rejected_answer_survives_a_failed_escalation(tmp_path, failure):
    router, _ = setup_router(tmp_path, ["bad", failure("down")])
    router.config.router.validation.enabled = True
    with pytest.raises(ValidationFailedError, match="escalation failed") as error:
        router.completion(MESSAGES, validator=lambda _: 0)
    assert error.value.content == "bad"
    assert isinstance(error.value.__cause__, failure)
    assert len(error.value.attempts) == 2
