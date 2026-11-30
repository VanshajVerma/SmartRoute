"""Run fair offline comparisons on a shared dataset and registry snapshot."""

import random
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from smartroute.benchmark.datasets import Dataset, DatasetMetadata
from smartroute.benchmark.evaluator import HistoricalQuality, ReplayObservation
from smartroute.benchmark.metrics import (
    AggregateMetrics,
    BenchmarkRecord,
    ComparisonMetrics,
    aggregate,
    compare,
)
from smartroute.benchmark.simulator import STRATEGIES, Strategy, choose_model
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import ChatMessage, ComplexityConfig, RoutingConstraints
from smartroute.models import ModelMetadata, ModelRegistry
from smartroute.tracking.cost import estimate_usage_cost

Mode = Literal["simulation", "replay"]


class StrategyResult(BaseModel):
    strategy: Strategy
    deployable: bool
    records: list[BenchmarkRecord]
    metrics: AggregateMetrics
    comparison: ComparisonMetrics


class HistoricalSnapshot(BaseModel):
    """Explicit task/provider/version evaluator summary, never fetched implicitly."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_type: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    mean_quality: float = Field(ge=0, le=1, allow_inf_nan=False)
    sample_count: int = Field(ge=1)
    methods: tuple[str, ...] = Field(min_length=1)


class BenchmarkReport(BaseModel):
    """Self-contained provenance and results, excluding prompt and response text."""

    model_config = ConfigDict(extra="forbid")

    mode: Mode
    dataset_metadata: DatasetMetadata
    dataset_version: str
    dataset_size: int
    seed: int
    baseline: Strategy
    constraints: RoutingConstraints
    complexity_config: ComplexityConfig
    models: list[ModelMetadata]
    evaluation_settings: dict[str, str] = Field(default_factory=dict)
    quality_history: list[HistoricalQuality]
    advanced_history: list[HistoricalSnapshot] = Field(default_factory=list)
    advanced_objective: Literal["cost", "balanced", "quality", "latency"] = "balanced"
    advanced_weights: dict[str, float] = Field(default_factory=dict)
    advanced_history_enabled: bool = False
    observations: list[ReplayObservation]
    assumptions: list[str]
    results: list[StrategyResult]


def run_benchmark(
    dataset: Dataset,
    registry: ModelRegistry,
    *,
    mode: Mode = "simulation",
    strategies: Sequence[Strategy] = (
        "always_cheap",
        "always_strong",
        "random",
        "complexity",
        "quality_aware",
    ),
    constraints: RoutingConstraints | None = None,
    complexity_config: ComplexityConfig | None = None,
    observations: Sequence[ReplayObservation] = (),
    quality_history: Sequence[HistoricalQuality] = (),
    seed: int = 0,
    baseline: Strategy = "always_cheap",
    evaluation_settings: dict[str, str] | None = None,
    advanced_objective: Literal["cost", "balanced", "quality", "latency"] = "balanced",
    advanced_weights: dict[str, float] | None = None,
    advanced_history: Sequence[HistoricalSnapshot] | None = None,
) -> BenchmarkReport:
    """Compare strategies without provider calls. Replay inputs must match this run.

    The historical quality input must be independent of replay outcomes. Replay
    observations must have been collected under the same request/evaluation
    conditions beyond the explicitly checked dataset, model ID and output budget.
    """
    if mode not in ("simulation", "replay"):
        raise ValueError("mode must be simulation or replay")
    if not strategies or len(set(strategies)) != len(strategies):
        raise ValueError("strategies must be nonempty and unique")
    if any(strategy not in STRATEGIES for strategy in strategies):
        raise ValueError("unknown benchmark strategy")
    if baseline not in strategies:
        raise ValueError("baseline must be included in strategies")
    if mode == "simulation" and ("oracle" in strategies or observations):
        raise ValueError("oracle and replay observations require replay mode")

    # Snapshot/revalidate mutable inputs before computing provenance or selection.
    dataset = Dataset.model_validate(dataset.model_dump())
    registry = ModelRegistry(
        [ModelMetadata.model_validate(m.model_dump()) for m in registry.models]
    )
    if not registry.models:
        raise ValueError("registry must not be empty")
    limits = RoutingConstraints.model_validate(
        (constraints or RoutingConstraints()).model_dump()
    )
    complexity = ComplexityConfig.model_validate(
        (complexity_config or ComplexityConfig()).model_dump()
    )
    from smartroute.config.schemas import RouterSettings

    policy = RouterSettings(
        objective=advanced_objective,
        weights=advanced_weights
        if advanced_weights is not None
        else {"quality": 1.0, "cost": 1.0, "latency": 1.0},
    )
    advanced = {}
    identities = {(m.provider, m.model_id) for m in registry.models}
    for raw_snapshot in advanced_history or ():
        snapshot = HistoricalSnapshot.model_validate(raw_snapshot.model_dump())
        history_key = (snapshot.task_type, snapshot.provider, snapshot.model_id)
        if (
            snapshot.provider,
            snapshot.model_id,
        ) not in identities or history_key in advanced:
            raise ValueError("invalid or duplicate advanced history identity")
        advanced[history_key] = snapshot
    ids = {item.id for item in dataset.items}
    model_names = {model.name for model in registry.models}
    observed: dict[tuple[str, str], ReplayObservation] = {}
    for raw in observations:
        obs = ReplayObservation.model_validate(raw.model_dump())
        if obs.dataset_version != dataset.version:
            raise ValueError("observation dataset version does not match")
        if obs.prompt_id not in ids or obs.model not in model_names:
            raise ValueError("observation references an unknown prompt or model")
        if obs.model_id != registry.get(obs.model).model_id:
            raise ValueError("observation model version does not match")
        if obs.expected_output_tokens != limits.expected_output_tokens:
            raise ValueError("observation output token budget does not match")
        key = (obs.prompt_id, obs.model)
        if key in observed:
            raise ValueError("duplicate observation for prompt and model")
        observed[key] = obs
    history: dict[tuple[str, str], HistoricalQuality] = {}
    for raw_history in quality_history:
        historical = HistoricalQuality.model_validate(raw_history.model_dump())
        if historical.model not in model_names:
            raise ValueError("historical quality references an unknown model")
        key = (historical.task_type, historical.model)
        if key in history:
            raise ValueError("duplicate historical quality for task and model")
        history[key] = historical

    analyses = {
        item.id: analyze(
            [ChatMessage(role="user", content=item.prompt)],
            complexity,
            context_window=max(model.context_window for model in registry.models),
        )
        for item in dataset.items
    }
    all_records: dict[Strategy, list[BenchmarkRecord]] = {}
    for strategy in strategies:
        rng = random.Random(seed)
        records: list[BenchmarkRecord] = []
        for item in dataset.items:
            analysis = analyses[item.id]
            row_observations = {
                name: obs
                for (prompt_id, name), obs in observed.items()
                if prompt_id == item.id
            }
            name, eligible, reason = choose_model(
                strategy,
                analysis,
                registry,
                limits,
                task_type=item.task_type,
                rng=rng,
                history=history,
                observations=row_observations,
                advanced_objective=policy.objective,
                advanced_weights=policy.weights,
                advanced_history=(
                    {
                        (provider, model_id): summary
                        for (task, provider, model_id), summary in advanced.items()
                        if task == analysis.task_type
                    }
                    if advanced_history is not None
                    else None
                ),
            )
            model = registry.get(name) if name is not None else None
            selected_obs = row_observations.get(name) if name is not None else None
            records.append(
                BenchmarkRecord(
                    prompt_id=item.id,
                    task_type=item.task_type,
                    analysis=analysis,
                    eligible_models=eligible,
                    model=name,
                    model_id=model.model_id if model else None,
                    provider=model.provider if model else None,
                    reason=reason,
                    simulated_cost=(
                        registry.estimate_cost(
                            name, analysis.input_tokens, limits.expected_output_tokens
                        )
                        if name is not None
                        else None
                    ),
                    observation_found=selected_obs is not None,
                    success=selected_obs.success if selected_obs else None,
                    passed=selected_obs.passed if selected_obs else None,
                    quality=selected_obs.quality if selected_obs else None,
                    latency_ms=selected_obs.latency_ms if selected_obs else None,
                    input_tokens=selected_obs.input_tokens if selected_obs else None,
                    output_tokens=selected_obs.output_tokens if selected_obs else None,
                    actual_cost=selected_obs.actual_cost if selected_obs else None,
                    usage_based_cost=(
                        estimate_usage_cost(
                            model, selected_obs.input_tokens, selected_obs.output_tokens
                        )
                        if model is not None and selected_obs is not None
                        else None
                    ),
                )
            )
        all_records[strategy] = records

    results = [
        StrategyResult(
            strategy=strategy,
            deployable=strategy != "oracle",
            records=all_records[strategy],
            metrics=aggregate(all_records[strategy]),
            comparison=compare(all_records[strategy], all_records[baseline], baseline),
        )
        for strategy in strategies
    ]
    return BenchmarkReport(
        mode=mode,
        dataset_metadata=dataset.metadata,
        dataset_version=dataset.version,
        dataset_size=len(dataset.items),
        seed=seed,
        baseline=baseline,
        constraints=limits,
        complexity_config=complexity,
        models=sorted(registry.models, key=lambda model: model.name),
        evaluation_settings=dict(evaluation_settings or {}),
        quality_history=sorted(
            history.values(), key=lambda item: (item.task_type, item.model)
        ),
        advanced_history=sorted(
            advanced.values(),
            key=lambda item: (item.task_type, item.provider, item.model_id),
        ),
        advanced_objective=policy.objective,
        advanced_weights=policy.weights,
        advanced_history_enabled=advanced_history is not None,
        observations=sorted(
            observed.values(), key=lambda item: (item.prompt_id, item.model)
        ),
        assumptions=[
            "All strategies use the same prompts, analyzer, eligibility "
            "and output token budget.",
            "Costs labeled simulated use estimated input and output tokens "
            "and the pricing snapshot; not actual charges.",
            "Simulation does not measure quality, success, or latency.",
            "Advanced history is evaluator-derived; mixed-method means are "
            "assumptions, not ground truth.",
            "Replay values are supplied observations, not live measurements "
            "in this run; missing values remain unknown.",
            "Replay requires equivalent request and evaluation conditions; "
            "dataset, model ID and output budget are checked.",
            "Scores and pass decisions are caller-supplied evaluator outcomes, "
            "not automatically verified or ground truth.",
            "Quality-aware history must be independent of replay outcomes; "
            "unknown history falls back to cheapest.",
            "Strong means highest configured tier, not measured quality.",
            "Oracle selects the lowest estimated-cost observed passing candidate; "
            "missing outcomes prevent a true global oracle. It is offline only.",
            "Each cost comparison requires complete values of its stated cost type; "
            "quality retention uses paired observed scores only.",
            "Latency percentiles use linear interpolation at (n-1)*p/100 "
            "over observed values.",
            "Success and failure rates use only known execution outcomes; "
            "escalation is not observed.",
            "Metadata, model labels and evaluation settings are included verbatim; "
            "do not put secrets or prompts in these fields.",
        ],
        results=results,
    )
