"""Tests for provider-independent metadata, filtering and ranking."""

import math
import socket

import pytest
from pydantic import ValidationError

from smartroute.core.analyzer import analyze
from smartroute.core.schemas import (
    ChatMessage,
    ComplexityConfig,
    RequestAnalysis,
    RoutingConstraints,
)
from smartroute.core.selector import select_model
from smartroute.models import ModelMetadata, ModelRegistry


def model(name: str, **overrides: object) -> ModelMetadata:
    data: dict[str, object] = {
        "name": name,
        "provider": "provider",
        "model": name + "-id",
        "tier": "medium",
        "input_price_per_million": 2.0,
        "output_price_per_million": 4.0,
        "context_window": 2000,
        "capabilities": ["tool_use", "structured_output", "multimodal"],
        "enabled": True,
    }
    data.update(overrides)
    if "model_id" in overrides and "model" not in overrides:
        del data["model"]
    return ModelMetadata.model_validate(data)


def analysis(**overrides: object) -> RequestAnalysis:
    data: dict[str, object] = {
        "task_type": "general",
        "input_tokens": 1000,
        "context_tokens": 800,
        "contains_code": False,
        "requires_reasoning": False,
        "requires_tool_use": False,
        "requires_structured_output": False,
        "requires_multimodal": False,
        "complexity_score": 0.5,
        "complexity_tier": "medium",
        "signals": {},
    }
    data.update(overrides)
    return RequestAnalysis.model_validate(data)


def test_metadata_alias_validation_and_registry() -> None:
    first = model("first")
    assert first.model_id == "first-id"
    assert model("second", model_id="explicit").model_id == "explicit"
    registry = ModelRegistry([first])
    assert registry.get("first") == first
    with pytest.raises(KeyError):
        registry.get("missing")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(first)
    registry.register(model("second"))
    assert [item.name for item in registry.models] == ["first", "second"]
    registry.set_enabled("first", False)
    assert not registry.get("first").enabled
    assert first.enabled


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tier", "invalid"),
        ("input_price_per_million", -1),
        ("output_price_per_million", math.inf),
        ("context_window", 0),
        ("quality", 1.1),
        ("latency_ms", math.nan),
    ],
)
def test_invalid_metadata_is_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        model("invalid", **{field: value})


def test_cost_estimate_uses_both_prices_and_configured_output() -> None:
    registry = ModelRegistry([model("test")])
    decision = select_model(
        analysis(), registry, RoutingConstraints(expected_output_tokens=500), "cost"
    )
    assert decision.estimated_cost == pytest.approx(0.004)
    assert registry.estimate_cost("test", 1000, 500) == pytest.approx(0.004)
    assert decision.decision_metadata["estimated_output_tokens"] == 500
    with pytest.raises(ValueError, match="non-negative"):
        registry.estimate_cost("test", -1, 0)


@pytest.mark.parametrize(
    ("overrides", "constraints", "request_overrides", "reason"),
    [
        ({"enabled": False}, {}, {}, "disabled"),
        ({"capabilities": []}, {}, {"requires_tool_use": True}, "tool_use"),
        ({"capabilities": []}, {"require_tool_support": True}, {}, "tool_use"),
        (
            {"capabilities": []},
            {},
            {"requires_structured_output": True},
            "structured_output",
        ),
        ({"capabilities": []}, {}, {"requires_multimodal": True}, "multimodal"),
        ({"context_window": 1255}, {}, {}, "context window"),
        ({}, {"max_cost_per_request": 0.003}, {}, "cost"),
        ({}, {"allowed_providers": ["other"]}, {}, "provider"),
        ({}, {"allowed_providers": []}, {}, "provider"),
        ({"latency_ms": 101}, {"max_latency_ms": 100}, {}, "latency exceeds"),
        ({}, {"max_latency_ms": 100}, {}, "latency unknown"),
    ],
)
def test_filters_before_ranking(
    overrides: dict[str, object],
    constraints: dict[str, object],
    request_overrides: dict[str, object],
    reason: str,
) -> None:
    bad = model("bad", **overrides)
    good = model("good", provider="other", latency_ms=50, context_window=5000)
    # Ensure the eligible option remains within the cost limit in this case.
    if "max_cost_per_request" in constraints:
        good = model(
            "good",
            provider="other",
            input_price_per_million=0,
            output_price_per_million=0,
            latency_ms=50,
        )
    if constraints.get("allowed_providers") == []:
        with pytest.raises(ValueError, match="No eligible model"):
            select_model(
                analysis(**request_overrides),
                ModelRegistry([bad]),
                RoutingConstraints.model_validate(constraints),
                "quality",
            )
        return
    decision = select_model(
        analysis(**request_overrides),
        ModelRegistry([bad, good]),
        RoutingConstraints.model_validate(constraints),
        "quality",
    )
    assert decision.selected_model == "good"
    assert reason in decision.rejected_candidates[0]["reason"]


def test_context_and_limits_are_inclusive() -> None:
    candidate = model("boundary", context_window=1256, latency_ms=100)
    decision = select_model(
        analysis(),
        ModelRegistry([candidate]),
        RoutingConstraints(max_cost_per_request=0.003024, max_latency_ms=100),
        "cost",
    )
    assert decision.selected_model == "boundary"
    assert decision.estimated_cost == pytest.approx(0.003024)
    with pytest.raises(ValueError, match="context window"):
        select_model(
            analysis(context_tokens=1001),
            ModelRegistry([candidate]),
            RoutingConstraints(),
        )


def test_no_eligible_model_and_unknown_objective_fail() -> None:
    with pytest.raises(ValueError, match="No eligible model"):
        select_model(analysis(), ModelRegistry([]), RoutingConstraints())
    with pytest.raises(ValueError, match="Unknown selection objective"):
        select_model(
            analysis(), ModelRegistry([model("m")]), RoutingConstraints(), "other"
        )


def test_selection_does_not_make_network_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def reject_connection(*args: object, **kwargs: object) -> None:
        raise AssertionError("selection must not make a network call")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    decision = select_model(
        analysis(), ModelRegistry([model("m")]), RoutingConstraints()
    )
    assert decision.selected_model == "m"


def test_objectives_use_observed_metrics_and_configured_weights() -> None:
    cheap = model(
        "cheap",
        input_price_per_million=1,
        output_price_per_million=1,
        quality=0.2,
        latency_ms=300,
    )
    strong = model(
        "strong",
        input_price_per_million=3,
        output_price_per_million=3,
        quality=0.9,
        latency_ms=100,
    )
    registry = ModelRegistry([cheap, strong])
    constraints = RoutingConstraints()
    assert (
        select_model(analysis(), registry, constraints, "cost").selected_model
        == "cheap"
    )
    quality = select_model(analysis(), registry, constraints, "quality")
    assert quality.selected_model == "strong"
    assert quality.estimated_latency_ms == 100
    assert (
        select_model(analysis(), registry, constraints, "latency").selected_model
        == "strong"
    )
    assert select_model(analysis(), registry, constraints).selected_model == "strong"
    weighted = select_model(
        analysis(),
        registry,
        constraints,
        weights={"quality": 1, "cost": 3, "latency": 1},
    )
    assert weighted.selected_model == "cheap"
    assert weighted.decision_metadata["balanced_metrics"] == [
        "quality",
        "cost",
        "latency",
    ]


def test_incomplete_observations_are_never_invented() -> None:
    observed = model("observed", quality=0.9, latency_ms=200, input_price_per_million=4)
    unknown = model("unknown", input_price_per_million=1)
    registry = ModelRegistry([observed, unknown])
    constraints = RoutingConstraints()
    for objective in ("quality", "latency"):
        decision = select_model(analysis(), registry, constraints, objective)
        assert decision.selected_model == "observed"
        assert decision.decision_metadata["missing_information"] == [
            "quality",
            "latency",
        ]
        assert "known quality or latency" in decision.reason
    balanced = select_model(analysis(), registry, constraints)
    assert balanced.selected_model == "unknown"
    assert balanced.estimated_latency_ms is None
    assert balanced.decision_metadata["balanced_metrics"] == ["cost"]
    assert "known quality or latency" in balanced.reason


def test_analyzed_complexity_controls_default_balanced_tier() -> None:
    registry = ModelRegistry(
        [
            model("fast", tier="simple", input_price_per_million=1),
            model("capable", tier="complex", input_price_per_million=20),
        ]
    )
    config = ComplexityConfig()
    simple = analyze(
        [ChatMessage(role="user", content="Classify this feedback.")], config
    )
    complex_request = analyze(
        [
            ChatMessage(
                role="user",
                content=(
                    "Debug and optimize this algorithm step by step and prove it. "
                    "It must satisfy constraints and must be correct, "
                    "must be efficient, must be tested, and must be documented. "
                    "Return the output as JSON."
                ),
            )
        ],
        config,
        context_window=100,
    )
    assert simple.complexity_tier == "simple"
    assert complex_request.complexity_tier == "complex"
    constraints = RoutingConstraints()
    assert select_model(simple, registry, constraints).selected_model == "fast"
    assert (
        select_model(complex_request, registry, constraints).selected_model == "capable"
    )
    assert (
        select_model(complex_request, registry, constraints, "cost").selected_model
        == "fast"
    )


def test_balanced_tier_fallback_obeys_hard_constraints() -> None:
    registry = ModelRegistry(
        [
            model("low", tier="simple"),
            model("middle", tier="medium", input_price_per_million=10),
            model("high", tier="complex", enabled=False),
        ]
    )
    decision = select_model(
        analysis(complexity_tier="complex"), registry, RoutingConstraints()
    )
    assert decision.selected_model == "middle"
    assert decision.decision_metadata["ranked_models"] == ["middle"]
    assert decision.rejected_candidates[0]["reason"] == "disabled"
    assert "No complex-tier model was eligible" in decision.reason

    registry.set_enabled("high", True)
    constrained = select_model(
        analysis(complexity_tier="medium"),
        registry,
        RoutingConstraints(
            allowed_providers=["provider"], max_cost_per_request=0.003024
        ),
    )
    assert constrained.selected_model == "high"
    assert "middle" in [
        candidate["model"] for candidate in constrained.rejected_candidates
    ]


def test_non_finite_estimated_cost_is_never_ranked() -> None:
    registry = ModelRegistry(
        [
            model(
                "overflow", input_price_per_million=1e308, context_window=2_000_000_000
            ),
            model("finite", context_window=2_000_000_000),
        ]
    )
    decision = select_model(
        analysis(input_tokens=1_000_000_000), registry, RoutingConstraints()
    )
    assert decision.selected_model == "finite"
    assert "not finite" in decision.rejected_candidates[0]["reason"]


def test_deterministic_ties_and_tier_preference() -> None:
    models = [
        model("z", tier="medium"),
        model("a", tier="medium"),
        model("low", tier="simple"),
    ]
    first = select_model(analysis(), ModelRegistry(models), RoutingConstraints())
    second = select_model(
        analysis(), ModelRegistry(list(reversed(models))), RoutingConstraints()
    )
    assert first.selected_model == second.selected_model == "a"
    assert first.estimated_cost == second.estimated_cost
    assert first.decision_metadata == second.decision_metadata
    assert first.reason


def test_invalid_weights_are_rejected() -> None:
    registry = ModelRegistry([model("m")])
    for weights in (
        {"cost": 1},
        {"cost": 1, "quality": -1, "latency": 1},
        {"cost": 0, "quality": 0, "latency": 0},
        {"cost": 1, "quality": float("nan"), "latency": 1},
    ):
        with pytest.raises(ValueError, match="weights"):
            select_model(analysis(), registry, RoutingConstraints(), weights=weights)
    with pytest.raises(ValueError, match="balanced"):
        select_model(analysis(), registry, RoutingConstraints(), "cost", weights={})
