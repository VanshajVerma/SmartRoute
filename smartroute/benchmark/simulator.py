"""Offline routing strategies, all using the core selector's eligibility."""

import random
from collections.abc import Mapping
from typing import Literal

from smartroute.benchmark.evaluator import HistoricalQuality, ReplayObservation
from smartroute.core.schemas import RequestAnalysis, RoutingConstraints
from smartroute.core.selector import QualitySummaryLike, select_model
from smartroute.exceptions import NoEligibleModelError
from smartroute.models import ModelRegistry

Strategy = Literal[
    "always_cheap",
    "always_strong",
    "random",
    "complexity",
    "quality_aware",
    "oracle",
    "advanced",
]
STRATEGIES: tuple[Strategy, ...] = (
    "always_cheap",
    "always_strong",
    "random",
    "complexity",
    "quality_aware",
    "advanced",
    "oracle",
)
_TIERS = {"simple": 0, "medium": 1, "complex": 2}


def choose_model(
    strategy: Strategy,
    analysis: RequestAnalysis,
    registry: ModelRegistry,
    constraints: RoutingConstraints,
    *,
    task_type: str,
    rng: random.Random,
    history: Mapping[tuple[str, str], HistoricalQuality],
    observations: Mapping[str, ReplayObservation],
    advanced_objective: str = "balanced",
    advanced_weights: Mapping[str, float] | None = None,
    advanced_history: Mapping[tuple[str, str], QualitySummaryLike] | None = None,
) -> tuple[str | None, list[str], str]:
    """Select from the exact eligibility set returned by the core selector."""
    try:
        decision = select_model(analysis, registry, constraints, objective="cost")
    except NoEligibleModelError:
        return None, [], "No model satisfies the shared eligibility constraints."
    # The selector publishes this list as part of its routing decision contract.
    eligible_value = decision.decision_metadata["eligible_models"]
    if not isinstance(eligible_value, list) or not all(
        isinstance(name, str) for name in eligible_value
    ):
        raise TypeError("selector returned invalid eligible_models")
    eligible: list[str] = sorted(eligible_value)

    def cost(name: str) -> float:
        return registry.estimate_cost(
            name, analysis.input_tokens, constraints.expected_output_tokens
        )

    if strategy == "always_cheap":
        return decision.selected_model, eligible, "Lowest estimated cost."
    if strategy == "always_strong":
        name = min(eligible, key=lambda n: (-_TIERS[registry.get(n).tier], cost(n), n))
        return name, eligible, "Highest configured tier; tier is not measured quality."
    if strategy == "random":
        return (
            rng.choice(eligible),
            eligible,
            "Seeded uniform choice among eligible models.",
        )
    if strategy == "complexity":
        selected = select_model(analysis, registry, constraints, objective="balanced")
        return selected.selected_model, eligible, "Core balanced complexity selector."
    if strategy == "advanced":
        selected = select_model(
            analysis,
            registry,
            constraints,
            objective=advanced_objective,
            weights=advanced_weights if advanced_objective == "balanced" else None,
            quality_history=advanced_history,
        )
        return selected.selected_model, eligible, selected.reason
    if strategy == "quality_aware":
        known = [name for name in eligible if (task_type, name) in history]
        if not known:
            return (
                decision.selected_model,
                eligible,
                "No historical quality; cheapest fallback.",
            )
        name = min(known, key=lambda n: (-history[(task_type, n)].quality, cost(n), n))
        return (
            name,
            eligible,
            "Highest known task-specific historical quality; cost breaks ties.",
        )
    if strategy == "oracle":
        passed = [
            name
            for name in eligible
            if name in observations and observations[name].passed is True
        ]
        if not passed:
            return (
                None,
                eligible,
                "No observed passing eligible model; oracle is unknown.",
            )
        return (
            min(passed, key=lambda n: (cost(n), n)),
            eligible,
            (
                "Retrospective lowest estimated-cost observed passing model; "
                "unseen outcomes may change the result; offline reference only."
            ),
        )
    raise ValueError(f"Unknown strategy: {strategy!r}")
