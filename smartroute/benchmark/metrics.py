"""Aggregate observed and simulated metrics without fabricating missing data."""

import math
from collections import Counter

from pydantic import BaseModel, ConfigDict, Field

from smartroute.core.schemas import RequestAnalysis


class BenchmarkRecord(BaseModel):
    """One strategy decision and, in replay, its explicitly recorded outcome."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str
    task_type: str
    analysis: RequestAnalysis
    eligible_models: list[str]
    model: str | None
    model_id: str | None
    provider: str | None
    reason: str
    simulated_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    observation_found: bool = False
    success: bool | None = None
    passed: bool | None = None
    quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    usage_based_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    actual_cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class AggregateMetrics(BaseModel):
    """Counts reveal coverage; total costs are unknown when any value is missing."""

    requests: int
    selected_count: int
    observed_count: int
    simulated_cost_count: int
    total_simulated_cost: float | None
    average_simulated_cost: float | None
    actual_cost_count: int
    total_actual_cost: float | None
    average_actual_cost: float | None
    usage_based_cost_count: int
    total_usage_based_cost: float | None
    average_usage_based_cost: float | None
    quality_count: int
    average_quality: float | None
    latency_count: int
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    success_count: int
    failure_count: int
    unknown_success_count: int
    success_rate: float | None
    failure_rate: float | None
    pass_count: int
    fail_evaluation_count: int
    unknown_evaluation_count: int
    routing_distribution: dict[str, int]
    escalation_rate: float | None = None


class ComparisonMetrics(BaseModel):
    """Comparisons versus the named baseline; quality is paired by prompt."""

    baseline: str
    simulated_cost_savings_percent: float | None
    actual_cost_savings_percent: float | None
    usage_based_cost_savings_percent: float | None
    quality_retention_percent: float | None
    quality_paired_count: int


def percentile(values: list[float], percentile_value: float) -> float | None:
    """Linear interpolation at (n - 1) * percentile / 100; empty is unknown."""
    if not math.isfinite(percentile_value) or not 0 <= percentile_value <= 100:
        raise ValueError("percentile must be between 0 and 100")
    if any(not math.isfinite(value) for value in values):
        raise ValueError("percentile values must be finite")
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _complete_total(values: list[float], count: int) -> float | None:
    return math.fsum(values) if count and len(values) == count else None


def aggregate(records: list[BenchmarkRecord]) -> AggregateMetrics:
    """Aggregate only recorded values; missing success is not a failure."""
    n = len(records)
    simulated = [r.simulated_cost for r in records if r.simulated_cost is not None]
    actual = [r.actual_cost for r in records if r.actual_cost is not None]
    usage = [r.usage_based_cost for r in records if r.usage_based_cost is not None]
    quality = [r.quality for r in records if r.quality is not None]
    latency = [r.latency_ms for r in records if r.latency_ms is not None]
    successes = sum(r.success is True for r in records)
    failures = sum(r.success is False for r in records)
    passed = sum(r.passed is True for r in records)
    failed = sum(r.passed is False for r in records)
    simulated_total = _complete_total(simulated, n)
    actual_total = _complete_total(actual, n)
    usage_total = _complete_total(usage, n)
    return AggregateMetrics(
        requests=n,
        selected_count=sum(r.model is not None for r in records),
        observed_count=sum(r.observation_found for r in records),
        simulated_cost_count=len(simulated),
        total_simulated_cost=simulated_total,
        average_simulated_cost=simulated_total / n
        if simulated_total is not None
        else None,
        actual_cost_count=len(actual),
        total_actual_cost=actual_total,
        average_actual_cost=actual_total / n if actual_total is not None else None,
        usage_based_cost_count=len(usage),
        total_usage_based_cost=usage_total,
        average_usage_based_cost=usage_total / n if usage_total is not None else None,
        quality_count=len(quality),
        average_quality=math.fsum(quality) / len(quality) if quality else None,
        latency_count=len(latency),
        p50_latency_ms=percentile(latency, 50),
        p95_latency_ms=percentile(latency, 95),
        success_count=successes,
        failure_count=failures,
        unknown_success_count=n - successes - failures,
        success_rate=successes / (successes + failures)
        if successes + failures
        else None,
        failure_rate=failures / (successes + failures)
        if successes + failures
        else None,
        pass_count=passed,
        fail_evaluation_count=failed,
        unknown_evaluation_count=n - passed - failed,
        routing_distribution=dict(
            sorted(Counter(r.model for r in records if r.model).items())
        ),
    )


def compare(
    records: list[BenchmarkRecord],
    baseline_records: list[BenchmarkRecord],
    baseline: str,
) -> ComparisonMetrics:
    """Compare complete simulated costs and matched observed-quality pairs."""
    by_id = {record.prompt_id: record for record in baseline_records}
    if len(by_id) != len(baseline_records) or len(
        {r.prompt_id for r in records}
    ) != len(records):
        raise ValueError("comparison prompt IDs must be unique")
    if set(by_id) != {record.prompt_id for record in records}:
        raise ValueError("comparison requires identical prompt IDs")
    current_metrics, baseline_metrics = aggregate(records), aggregate(baseline_records)

    def savings(
        current_cost: float | None, baseline_cost: float | None
    ) -> float | None:
        return (
            100 * (1 - current_cost / baseline_cost)
            if current_cost is not None
            and baseline_cost is not None
            and baseline_cost > 0
            else None
        )

    pairs = [
        (record.quality, by_id[record.prompt_id].quality)
        for record in records
        if record.quality is not None and by_id[record.prompt_id].quality is not None
    ]
    current_quality = math.fsum(a for a, _ in pairs if a is not None)
    baseline_quality = math.fsum(b for _, b in pairs if b is not None)
    retention = (
        100 * current_quality / baseline_quality if baseline_quality > 0 else None
    )
    return ComparisonMetrics(
        baseline=baseline,
        simulated_cost_savings_percent=savings(
            current_metrics.total_simulated_cost, baseline_metrics.total_simulated_cost
        ),
        actual_cost_savings_percent=savings(
            current_metrics.total_actual_cost, baseline_metrics.total_actual_cost
        ),
        usage_based_cost_savings_percent=savings(
            current_metrics.total_usage_based_cost,
            baseline_metrics.total_usage_based_cost,
        ),
        quality_retention_percent=retention,
        quality_paired_count=len(pairs),
    )
