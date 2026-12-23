"""Deterministic, provider-independent candidate filtering and selection."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from smartroute.core.schemas import RequestAnalysis, RoutingConstraints, RoutingDecision
from smartroute.exceptions import NoEligibleModelError
from smartroute.models import ModelMetadata, ModelRegistry

_TIERS = {"simple": 0, "medium": 1, "complex": 2}
_METRICS = ("quality", "cost", "latency")
_DEFAULT_WEIGHTS = dict.fromkeys(_METRICS, 1.0)


class QualitySummaryLike(Protocol):
    """The immutable observation summary needed for reproducible selection."""

    @property
    def mean_quality(self) -> float: ...

    @property
    def sample_count(self) -> int: ...

    @property
    def methods(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class _Candidate:
    model: ModelMetadata
    cost: float


def _filter_candidates(
    analysis: RequestAnalysis, registry: ModelRegistry, constraints: RoutingConstraints
) -> tuple[list[_Candidate], list[dict[str, str]]]:
    candidates: list[_Candidate] = []
    rejected: list[dict[str, str]] = []
    # context_tokens is normally a subset of input_tokens, but use the larger
    # estimate for safety if an external analyzer supplies inconsistent values.
    required_context = max(analysis.input_tokens, analysis.context_tokens)
    required_context += constraints.expected_output_tokens

    for model in registry.models:
        reasons: list[str] = []
        try:
            cost = registry.estimate_cost(
                model.name, analysis.input_tokens, constraints.expected_output_tokens
            )
        except ValueError:
            cost = None
            reasons.append("cost estimate is not finite")
        if not model.enabled:
            reasons.append("disabled")
        if (
            analysis.requires_tool_use or constraints.require_tool_support
        ) and "tool_use" not in model.capabilities:
            reasons.append("missing tool_use capability")
        if (
            analysis.requires_structured_output
            and "structured_output" not in model.capabilities
        ):
            reasons.append("missing structured_output capability")
        if analysis.requires_multimodal and "multimodal" not in model.capabilities:
            reasons.append("missing multimodal capability")
        if required_context > model.context_window:
            reasons.append("context window exceeded")
        if (
            constraints.max_cost_per_request is not None
            and cost is not None
            and cost > constraints.max_cost_per_request
        ):
            reasons.append("estimated cost exceeds limit")
        if constraints.allowed_providers is not None and (
            model.provider not in constraints.allowed_providers
        ):
            reasons.append("provider not allowed")
        if constraints.max_latency_ms is not None:
            if model.latency_ms is None:
                reasons.append("latency unknown")
            elif model.latency_ms > constraints.max_latency_ms:
                reasons.append("latency exceeds limit")
        if reasons:
            rejected.append(
                {
                    "model": model.name,
                    "provider": model.provider,
                    "reason": "; ".join(reasons),
                }
            )
        elif cost is not None:
            candidates.append(_Candidate(model, cost))
    rejected.sort(key=lambda item: (item["model"], item["provider"]))
    return candidates, rejected


def _normalized(values: list[float], value: float) -> float:
    minimum, maximum = min(values), max(values)
    return (value - minimum) / (maximum - minimum) if maximum > minimum else 0.0


def select_model(
    analysis: RequestAnalysis,
    registry: ModelRegistry,
    constraints: RoutingConstraints,
    objective: str = "balanced",
    *,
    weights: Mapping[str, float] | None = None,
    quality_history: Mapping[tuple[str, str], QualitySummaryLike] | None = None,
    model_override: str | None = None,
) -> RoutingDecision:
    """Select without making provider calls.

    Supported objectives are ``cost``, ``balanced``, ``quality`` and
    ``latency``. Balanced first chooses the lowest eligible tier at or above
    the request tier, or the highest available tier below it if necessary.
    It then ranks models in that tier with configurable non-negative weights;
    a metric missing for any ranked model is omitted for all, not invented.
    Cost, quality and latency objectives rank all eligible tiers. Quality and
    latency objectives prefer observed values over unknown ones. Ties use cost
    (except for the cost objective), then tier proximity and name.

    An explicit ``quality_history`` snapshot uses (provider, model_id) keys
    for this analysis's task. Missing observations remain unknown. Sample
    counts and evaluator methods are surfaced as provenance; a mean across
    different methods is an assumption, not ground truth.
    """
    if objective not in {"cost", "balanced", "quality", "latency"}:
        raise ValueError(f"Unknown selection objective: {objective!r}")
    if weights is not None and objective != "balanced":
        raise ValueError("weights are only supported for the balanced objective")
    selected_weights = dict(_DEFAULT_WEIGHTS if weights is None else weights)
    if (
        selected_weights.keys() != set(_METRICS)
        or any(
            not math.isfinite(value) or value < 0 for value in selected_weights.values()
        )
        or not any(selected_weights.values())
    ):
        raise ValueError(
            "weights must contain non-negative quality, cost and latency values"
        )
    weight_scale = max(selected_weights.values())
    scaled_weights = {
        metric: weight / weight_scale for metric, weight in selected_weights.items()
    }

    history_metadata: dict[str, object] = {}
    if quality_history is not None:
        models = []
        for model in registry.models:
            summary = quality_history.get((model.provider, model.model_id))
            if summary is not None and (
                not math.isfinite(summary.mean_quality)
                or not 0 <= summary.mean_quality <= 1
                or type(summary.sample_count) is not int
                or summary.sample_count < 1
                or not summary.methods
                or any(
                    not isinstance(method, str) or not method
                    for method in summary.methods
                )
            ):
                raise ValueError("Invalid quality history summary")
            history_metadata[model.name] = {
                "provider": model.provider,
                "model_id": model.model_id,
                "task_type": analysis.task_type,
                "mean_quality": summary.mean_quality if summary else None,
                "sample_count": summary.sample_count if summary else 0,
                "methods": sorted(set(summary.methods)) if summary else [],
            }
            models.append(
                model.model_copy(
                    update={"quality": summary.mean_quality if summary else None}
                )
            )
        registry = ModelRegistry(models)

    candidates, rejected = _filter_candidates(analysis, registry, constraints)
    if not candidates:
        raise NoEligibleModelError(
            f"No eligible model; rejected candidates: {rejected}"
        )

    ranked = candidates
    if model_override is not None:
        ranked = [
            candidate
            for candidate in candidates
            if candidate.model.name == model_override
        ]
        if not ranked:
            raise NoEligibleModelError(
                f"Override model {model_override!r} is not eligible"
            )
    elif objective == "balanced":
        request_tier = _TIERS[analysis.complexity_tier]
        tiers = {_TIERS[candidate.model.tier] for candidate in candidates}
        higher = [tier for tier in tiers if tier >= request_tier]
        selected_tier = min(higher) if higher else max(tiers)
        ranked = [c for c in candidates if _TIERS[c.model.tier] == selected_tier]

    missing = [
        metric
        for metric, attribute in (("quality", "quality"), ("latency", "latency_ms"))
        if any(getattr(candidate.model, attribute) is None for candidate in ranked)
    ]
    active_metrics = [
        metric
        for metric in _METRICS
        if metric not in missing and selected_weights[metric] > 0
    ]
    costs = [candidate.cost for candidate in ranked]
    qualities = [c.model.quality for c in ranked if c.model.quality is not None]
    latencies = [c.model.latency_ms for c in ranked if c.model.latency_ms is not None]
    utilities: dict[str, float] = {}
    for candidate in sorted(ranked, key=lambda item: item.model.name):
        utility = 0.0
        if "cost" in active_metrics:
            utility -= scaled_weights["cost"] * _normalized(costs, candidate.cost)
        if "quality" in active_metrics and candidate.model.quality is not None:
            utility += scaled_weights["quality"] * _normalized(
                qualities, candidate.model.quality
            )
        if "latency" in active_metrics and candidate.model.latency_ms is not None:
            utility -= scaled_weights["latency"] * _normalized(
                latencies, candidate.model.latency_ms
            )
        utilities[candidate.model.name] = utility

    def rank(candidate: _Candidate) -> tuple[float | int | str, ...]:
        model = candidate.model
        tier_delta = _TIERS[model.tier] - _TIERS[analysis.complexity_tier]
        tie = (
            abs(tier_delta),
            int(tier_delta < 0),
            model.name,
            model.provider,
            model.model_id,
        )
        if objective == "cost":
            return (candidate.cost, *tie)
        if objective == "quality":
            return (
                int(model.quality is None),
                -model.quality if model.quality is not None else 0.0,
                candidate.cost,
                *tie,
            )
        if objective == "latency":
            return (
                int(model.latency_ms is None),
                model.latency_ms if model.latency_ms is not None else 0.0,
                candidate.cost,
                *tie,
            )
        return (-utilities[model.name], candidate.cost, *tie)

    chosen = min(ranked, key=rank)
    required_context = max(analysis.input_tokens, analysis.context_tokens)
    required_context += constraints.expected_output_tokens
    leading = sorted(
        (name for name, value in analysis.signals.items() if value >= 0.1),
        key=lambda name: (-analysis.signals[name], name),
    )
    reason = (
        f"Request scored {analysis.complexity_tier} "
        f"({analysis.complexity_score:.2f}; strongest signals: "
        f"{', '.join(leading[:3]) or 'none'}"
        f"{'; follow-up, so earlier messages count' if analysis.follow_up else ''}). "
        f"Selected {chosen.model.name} ({chosen.model.tier} tier) for the "
        f"{objective} objective from {len(candidates)} eligible model(s), at an "
        f"estimated cost of {chosen.cost:.8g}."
    )
    if model_override is not None:
        reason += " The caller required this model."
    elif objective == "balanced":
        if chosen.model.tier != analysis.complexity_tier:
            reason += f" No {analysis.complexity_tier}-tier model was eligible."
        if len(ranked) > 1:
            reason += (
                f" Ranked {len(ranked)} {chosen.model.tier}-tier models on "
                f"{', '.join(active_metrics) or 'name only'}."
            )
    if missing and len(ranked) > 1:
        reason += f" Not every ranked model has a known {' or '.join(missing)}."
    if quality_history is not None:
        reason += (
            " Task-history scores are evaluator-derived; mixed-method means are "
            "assumptions, not ground truth."
        )
    return RoutingDecision(
        selected_model=chosen.model.name,
        selected_provider=chosen.model.provider,
        complexity_score=analysis.complexity_score,
        complexity_tier=analysis.complexity_tier,
        strategy="complexity",
        estimated_cost=chosen.cost,
        estimated_latency_ms=chosen.model.latency_ms,
        reason=reason,
        rejected_candidates=rejected,
        decision_metadata={
            "objective": objective,
            "signals": dict(analysis.signals),
            "follow_up": analysis.follow_up,
            "model_override": model_override,
            "quality_source": "task_history"
            if quality_history is not None
            else "model_metadata",
            "quality_history": history_metadata,
            "estimated_input_tokens": analysis.input_tokens,
            "estimated_output_tokens": constraints.expected_output_tokens,
            "context_tokens_required": required_context,
            "eligible_models": sorted(candidate.model.name for candidate in candidates),
            "ranked_models": sorted(candidate.model.name for candidate in ranked),
            "missing_information": missing,
            "balanced_weights": selected_weights if objective == "balanced" else {},
            "balanced_metrics": active_metrics if objective == "balanced" else [],
            "balanced_utilities": utilities if objective == "balanced" else {},
            "candidate_estimates": {
                candidate.model.name: {
                    "cost": candidate.cost,
                    "quality": candidate.model.quality,
                    "latency_ms": candidate.model.latency_ms,
                }
                for candidate in sorted(candidates, key=lambda item: item.model.name)
            },
        },
    )
