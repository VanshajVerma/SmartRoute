"""Focused tests for offline benchmark fairness, observations and reporting."""

import io
import json
import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from smartroute.benchmark import (
    STRATEGIES,
    Dataset,
    DatasetItem,
    DatasetMetadata,
    HistoricalQuality,
    ReplayObservation,
    evaluate_exact_match,
    evaluate_json_schema,
    evaluate_reference_similarity,
    exact_match,
    load_dataset,
    percentile,
    record_review,
    report_html,
    report_json,
    run_benchmark,
)
from smartroute.core.schemas import RoutingConstraints
from smartroute.models import ModelMetadata, ModelRegistry


def make_model(name: str, **changes: Any) -> ModelMetadata:
    data: dict[str, Any] = {
        "name": name,
        "provider": "p",
        "model": name + "-v1",
        "tier": "simple",
        "input_price_per_million": 1.0,
        "output_price_per_million": 1.0,
        "context_window": 1000,
        "latency_ms": 50,
        "capabilities": ["tool_use", "structured_output", "multimodal"],
    }
    data.update(changes)
    return ModelMetadata.model_validate(data)


def make_dataset() -> Dataset:
    return Dataset(
        metadata=DatasetMetadata(name="sample", source="fixture"),
        items=[
            DatasetItem(id="one", prompt="Classify this.", task_type="classification"),
            DatasetItem(id="two", prompt="Summarize this.", task_type="summarization"),
        ],
    )


def observation(
    dataset: Dataset, name: str, prompt_id: str = "one", **changes: Any
) -> ReplayObservation:
    data: dict[str, Any] = {
        "dataset_version": dataset.version,
        "prompt_id": prompt_id,
        "model": name,
        "model_id": name + "-v1",
        "expected_output_tokens": 256,
    }
    data.update(changes)
    return ReplayObservation.model_validate(data)


def test_jsonl_validation_and_stable_content_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = (
        '{"id":"1","prompt":"hello","task_type":"general","tags":["x"]}\n'
        '{"task_type":"math","prompt":"2+2","id":"2"}\n'
    )
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: io.StringIO(text))
    dataset = load_dataset("fixture.jsonl", metadata=DatasetMetadata(name="explicit"))
    assert dataset.metadata.name == "explicit"
    assert (
        dataset.version
        == Dataset(
            metadata=DatasetMetadata(name="different"), items=dataset.items
        ).version
    )
    assert (
        dataset.version
        != Dataset(
            metadata=dataset.metadata, items=list(reversed(dataset.items))
        ).version
    )
    monkeypatch.setattr(
        Path,
        "open",
        lambda *args, **kwargs: io.StringIO(
            '{"id":"1","prompt":"first","task_type":"general"}\n'
            '{"id":"1","prompt":"second","task_type":"general"}\n'
        ),
    )
    with pytest.raises(ValueError, match="unique"):
        load_dataset("fixture.jsonl")
    for bad in (
        '{"id":"1","prompt":"  ","task_type":"general"}',
        '{"id":"1","prompt":"hello"}',
        '{"id":"1","prompt":"secret-prompt","task_type": 2}',
        "not json",
    ):
        monkeypatch.setattr(Path, "open", lambda *args, **kwargs: io.StringIO(bad))
        with pytest.raises(ValueError, match="line 1") as exc:
            load_dataset("fixture.jsonl")
        assert "secret-prompt" not in str(exc.value)


def test_metadata_sidecar_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    record = '{"id":"1","prompt":"hello","task_type":"general"}\n'
    metadata = {
        "version": "1.0.0",
        "source": "fixture",
        "limitations": ["synthetic"],
        "dataset_file": "fixture.jsonl",
        "prompt_count": 1,
        "task_type_counts": {"general": 1},
    }

    def fake_open(path: Path, *args: object, **kwargs: object) -> io.StringIO:
        return io.StringIO(json.dumps(metadata) if path.suffix == ".json" else record)

    monkeypatch.setattr(Path, "open", fake_open)
    monkeypatch.setattr(Path, "exists", lambda path: path.suffix == ".json")
    dataset = load_dataset("fixture.jsonl")
    assert dataset.metadata.version == "1.0.0"
    assert dataset.metadata.limitations == ["synthetic"]
    assert dataset.metadata.name == "fixture"
    metadata["task_type_counts"] = {"general": 2}
    with pytest.raises(ValueError, match="task_type_counts"):
        load_dataset("fixture.jsonl")
    metadata["task_type_counts"] = {"general": 1}
    metadata["extra"] = "unknown"
    with pytest.raises(ValueError, match="metadata"):
        load_dataset("fixture.jsonl")
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_dataset(
            "fixture.jsonl",
            metadata=DatasetMetadata(name="x"),
            metadata_path="metadata.json",
        )


def test_simulation_seed_fairness_and_no_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("network not allowed")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    dataset = make_dataset()
    registry = ModelRegistry(
        [
            make_model("cheap"),
            make_model("strong", tier="complex", input_price_per_million=10),
        ]
    )
    first = run_benchmark(dataset, registry, seed=231)
    second = run_benchmark(dataset, registry, seed=231)
    assert report_json(first) == report_json(second)
    for result in first.results:
        assert [r.prompt_id for r in result.records] == ["one", "two"]
        assert [r.eligible_models for r in result.records] == [
            ["cheap", "strong"],
            ["cheap", "strong"],
        ]
        assert all(r.quality is None and r.latency_ms is None for r in result.records)
        assert result.metrics.quality_count == result.metrics.latency_count == 0
        assert result.metrics.unknown_success_count == 2
        assert result.metrics.total_actual_cost is None
        assert result.comparison.quality_retention_percent is None
    assert first.results[0].records[0].model == "cheap"
    assert first.results[1].records[0].model == "strong"
    assert first.results[4].records[0].model == "cheap"
    assert "fallback" in first.results[4].records[0].reason
    assert first.results[0].metrics.average_simulated_cost is not None


@pytest.mark.parametrize(
    ("bad_changes", "constraints", "prompt"),
    [
        ({"enabled": False}, {}, "hello"),
        ({"context_window": 10}, {}, "hello"),
        ({"capabilities": []}, {}, "Use the calculator."),
        ({"capabilities": []}, {}, "Respond in JSON format."),
        ({"capabilities": []}, {}, "Describe the image."),
        (
            {"input_price_per_million": 999, "output_price_per_million": 999},
            {"max_cost_per_request": 0.001},
            "hello",
        ),
        ({"provider": "forbidden"}, {"allowed_providers": ["p"]}, "hello"),
        ({"latency_ms": None}, {"max_latency_ms": 100}, "hello"),
        ({"latency_ms": 101}, {"max_latency_ms": 100}, "hello"),
    ],
)
def test_every_strategy_uses_core_eligibility(
    bad_changes: dict[str, Any], constraints: dict[str, Any], prompt: str
) -> None:
    dataset = Dataset(
        metadata=DatasetMetadata(name="eligibility"),
        items=[DatasetItem(id="one", prompt=prompt, task_type="general")],
    )
    registry = ModelRegistry(
        [
            make_model("good", tier="simple"),
            make_model("bad", tier="complex", **bad_changes),
        ]
    )
    report = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=STRATEGIES,
        constraints=RoutingConstraints.model_validate(constraints),
        observations=[
            observation(dataset, "good", passed=True),
            observation(dataset, "bad", passed=True),
        ],
        quality_history=[
            HistoricalQuality(task_type="general", model="bad", quality=1)
        ],
    )
    assert all(result.records[0].model == "good" for result in report.results)
    assert all(
        result.records[0].eligible_models == ["good"] for result in report.results
    )
    assert all(
        result.records[0].analysis == report.results[0].records[0].analysis
        for result in report.results
    )
    assert not report.results[-1].deployable
    none_eligible = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=STRATEGIES,
        constraints=RoutingConstraints(allowed_providers=[]),
    )
    assert all(result.records[0].model is None for result in none_eligible.results)
    assert all(
        result.records[0].eligible_models == [] for result in none_eligible.results
    )
    assert all(
        result.metrics.total_simulated_cost is None for result in none_eligible.results
    )
    assert all(
        "No model" in result.records[0].reason for result in none_eligible.results
    )


def test_replay_missing_outcomes_oracle_and_actual_cost() -> None:
    dataset = make_dataset()
    registry = ModelRegistry(
        [
            make_model("cheap"),
            make_model(
                "strong",
                tier="complex",
                input_price_per_million=4,
                output_price_per_million=4,
            ),
        ]
    )
    report = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=("always_cheap", "always_strong", "quality_aware", "oracle"),
        observations=[
            observation(
                dataset,
                "cheap",
                success=True,
                passed=False,
                quality=0.4,
                latency_ms=10,
                input_tokens=100,
                output_tokens=50,
                actual_cost=0.2,
            ),
            observation(
                dataset, "strong", success=True, passed=True, quality=0.8, latency_ms=30
            ),
            observation(dataset, "cheap", "two", success=False, passed=False),
        ],
        quality_history=[
            HistoricalQuality(task_type="classification", model="strong", quality=0.9)
        ],
        evaluation_settings={"method": "human-reviewed"},
    )
    cheap, strong, quality, oracle = report.results
    assert cheap.metrics.observed_count == 2
    assert cheap.metrics.total_actual_cost is None
    assert cheap.metrics.actual_cost_count == 1
    assert cheap.records[0].usage_based_cost == pytest.approx(0.00015)
    assert cheap.records[0].actual_cost == 0.2
    assert strong.comparison.quality_retention_percent == pytest.approx(200)
    assert strong.comparison.quality_paired_count == 1
    assert strong.metrics.unknown_success_count == 1
    assert quality.records[0].model == "strong"
    assert quality.records[1].model == "cheap"
    assert oracle.records[0].model == "strong"
    assert oracle.records[1].model is None
    assert oracle.metrics.total_simulated_cost is None
    assert oracle.comparison.simulated_cost_savings_percent is None
    assert oracle.deployable is False
    assert report.evaluation_settings["method"] == "human-reviewed"


def test_mismatched_replay_inputs_rejected() -> None:
    dataset = make_dataset()
    registry = ModelRegistry([make_model("cheap")])
    valid = observation(dataset, "cheap", success=True)
    for invalid in (
        valid.model_copy(update={"dataset_version": "other"}),
        valid.model_copy(update={"model_id": "wrong"}),
        valid.model_copy(update={"prompt_id": "unknown"}),
        valid.model_copy(update={"expected_output_tokens": 42}),
    ):
        with pytest.raises(ValueError):
            run_benchmark(dataset, registry, mode="replay", observations=[invalid])
    with pytest.raises(ValueError, match="duplicate"):
        run_benchmark(dataset, registry, mode="replay", observations=[valid, valid])
    with pytest.raises(ValueError, match="replay mode"):
        run_benchmark(dataset, registry, strategies=("always_cheap", "oracle"))
    with pytest.raises(ValueError, match="replay mode"):
        run_benchmark(dataset, registry, observations=[valid])
    with pytest.raises(ValidationError):
        observation(dataset, "cheap", success=False, passed=True)
    assert exact_match("a", "a") and not exact_match("a ", "a")


def test_percentiles_and_zero_baselines() -> None:
    assert percentile([], 50) is None
    assert percentile([30, 0, 10, 20], 50) == 15
    assert percentile([30, 0, 10, 20], 95) == pytest.approx(28.5)
    with pytest.raises(ValueError):
        percentile([1], 101)
    dataset = make_dataset()
    registry = ModelRegistry(
        [
            make_model("cheap", input_price_per_million=0, output_price_per_million=0),
            make_model("strong", tier="complex"),
        ]
    )
    report = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=("always_cheap", "always_strong"),
        observations=[
            observation(dataset, "cheap", quality=0, latency_ms=0),
            observation(dataset, "strong", quality=0.8, latency_ms=100),
        ],
    )
    comparison = report.results[1].comparison
    assert comparison.simulated_cost_savings_percent is None
    assert comparison.quality_retention_percent is None
    assert comparison.quality_paired_count == 1


def test_evaluators_do_not_execute_code_or_use_judges() -> None:
    class Output(BaseModel):
        answer: int

    assert evaluate_exact_match("yes", "yes").quality == 1
    assert evaluate_exact_match("yes ", "yes").passed is False
    assert evaluate_json_schema('{"answer": 2}', Output).passed is True
    invalid = evaluate_json_schema('{"answer": "secret-output"}', Output)
    assert invalid.passed is False
    assert "secret-output" not in invalid.model_dump_json()
    assert evaluate_reference_similarity("abcd", "abce").quality == 0.75
    review = record_review("llm_judge", quality=0.7)
    assert review.quality == 0.7 and review.method == "llm_judge"
    assert "not independently verified" in review.limitation
    with pytest.raises(ValueError, match="requires"):
        record_review("human")
    with pytest.raises(ValidationError):
        record_review("rubric", quality=2)


def test_complete_cost_savings_and_replay_latency() -> None:
    dataset = make_dataset()
    registry = ModelRegistry(
        [
            make_model("cheap", input_price_per_million=1, output_price_per_million=1),
            make_model(
                "strong",
                tier="complex",
                input_price_per_million=2,
                output_price_per_million=2,
            ),
        ]
    )
    observations = []
    for model, charge in (("cheap", 1.0), ("strong", 2.0)):
        for prompt_id, latency in (("one", 0), ("two", 100)):
            observations.append(
                observation(
                    dataset,
                    model,
                    prompt_id,
                    success=True,
                    quality=1,
                    latency_ms=latency,
                    actual_cost=charge,
                    input_tokens=100,
                    output_tokens=100,
                )
            )
    report = run_benchmark(
        dataset,
        registry,
        mode="replay",
        strategies=("always_cheap", "always_strong"),
        baseline="always_strong",
        observations=observations,
    )
    cheap = report.results[0]
    assert cheap.comparison.simulated_cost_savings_percent == pytest.approx(50)
    assert cheap.comparison.actual_cost_savings_percent == pytest.approx(50)
    assert cheap.comparison.usage_based_cost_savings_percent == pytest.approx(50)
    assert cheap.comparison.quality_retention_percent == 100
    assert cheap.metrics.p50_latency_ms == 50
    assert cheap.metrics.p95_latency_ms == 95
    assert cheap.metrics.average_actual_cost == 1


def test_reports_are_offline_escaped_and_exclude_prompts() -> None:
    injection = "</script><script>alert('x')</script>"
    dataset = Dataset(
        metadata=DatasetMetadata(name=injection),
        items=[DatasetItem(id="one", prompt="SENSITIVE_PROMPT", task_type="general")],
    )
    registry = ModelRegistry([make_model(injection)])
    report = run_benchmark(dataset, registry)
    raw = report_json(report)
    assert json.loads(raw)["mode"] == "simulation"
    assert "SENSITIVE_PROMPT" not in raw
    page = report_html(report)
    assert page == report_html(report)
    assert "SENSITIVE_PROMPT" not in page
    assert injection not in page
    assert "&lt;/script&gt;" in page
    assert "Simulated cost" in page
    assert "Oracle is an offline reference" in page
    assert "Plotly.newPlot" in page
    assert "<script src=" not in page
