"""Offline benchmark integration and report safety."""

import socket

import pytest

from smartroute.benchmark.datasets import Dataset, DatasetItem, DatasetMetadata
from smartroute.benchmark.evaluator import ReplayObservation
from smartroute.benchmark.reports import report_html, report_json
from smartroute.benchmark.runner import run_benchmark
from smartroute.config import load_config
from smartroute.core.schemas import RoutingConstraints
from smartroute.models import ModelRegistry


def test_offline_simulation_is_fair_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline benchmark attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    dataset = Dataset(
        metadata=DatasetMetadata(name="test"),
        items=[
            DatasetItem(id="one", prompt="Hello", task_type="general"),
            DatasetItem(id="two", prompt="Return JSON.", task_type="extraction"),
        ],
    )
    registry = ModelRegistry(load_config("configs/example.yaml").models)
    first = run_benchmark(dataset, registry, seed=7)
    second = run_benchmark(dataset, registry, seed=7)
    assert first == second
    expected_ids = ["one", "two"]
    expected_eligibility = [r.eligible_models for r in first.results[0].records]
    assert expected_eligibility[1] == ["balanced", "powerful"]
    for result in first.results:
        assert [r.prompt_id for r in result.records] == expected_ids
        assert [r.eligible_models for r in result.records] == expected_eligibility
        assert result.metrics.average_quality is None
        assert result.metrics.p95_latency_ms is None
        assert result.metrics.total_actual_cost is None
        assert result.records[1].model in expected_eligibility[1]


def test_report_escapes_labels_and_omits_prompts() -> None:
    payload = "</pre><script>alert('unsafe')</script>"
    dataset = Dataset(
        metadata=DatasetMetadata(name=payload),
        items=[DatasetItem(id="1", prompt="private prompt text", task_type="general")],
    )
    registry = ModelRegistry(load_config("configs/example.yaml").models)
    report = run_benchmark(dataset, registry)
    rendered = report_html(report)
    assert payload not in rendered
    assert "&lt;/pre&gt;" in rendered
    assert "private prompt text" not in rendered
    assert "private prompt text" not in report_json(report)
    assert "<script src=" not in rendered


def test_unroutable_prompt_is_reported_instead_of_skipped() -> None:
    dataset = Dataset(
        metadata=DatasetMetadata(name="test"),
        items=[DatasetItem(id="1", prompt="Hello", task_type="general")],
    )
    registry = ModelRegistry(load_config("configs/example.yaml").models)
    report = run_benchmark(
        dataset,
        registry,
        constraints=RoutingConstraints(expected_output_tokens=100_000),
    )
    for result in report.results:
        assert result.records[0].model is None
        assert result.records[0].eligible_models == []
        assert "eligib" in result.records[0].reason.lower()
        assert result.metrics.total_simulated_cost is None


def test_replay_does_not_invent_missing_outcomes() -> None:
    dataset = Dataset(
        metadata=DatasetMetadata(name="test"),
        items=[DatasetItem(id="1", prompt="Hello", task_type="general")],
    )
    registry = ModelRegistry(load_config("configs/example.yaml").models)
    observed = ReplayObservation(
        dataset_version=dataset.version,
        prompt_id="1",
        model="fast",
        model_id="mock-fast",
        expected_output_tokens=256,
        success=True,
        passed=True,
        quality=0.8,
        latency_ms=125,
        input_tokens=2,
        output_tokens=3,
        actual_cost=0.001,
    )
    report = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=("always_cheap", "always_strong", "oracle"),
        observations=[observed],
    )
    cheap, strong, oracle = report.results
    assert cheap.metrics.total_actual_cost == 0.001
    assert cheap.metrics.average_quality == 0.8
    assert strong.metrics.observed_count == 0
    assert strong.metrics.failure_count == 0
    assert strong.metrics.unknown_success_count == 1
    assert strong.metrics.total_actual_cost is None
    assert not oracle.deployable
    assert oracle.records[0].model == "fast"
