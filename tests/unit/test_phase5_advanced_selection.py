"""Reproducible task-specific quality and policy selection."""

from pathlib import Path

import pytest

from smartroute import SmartRouter
from smartroute.config import load_config
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import ChatMessage, ComplexityConfig, RoutingConstraints
from smartroute.core.selector import select_model
from smartroute.models import ModelMetadata, ModelRegistry
from smartroute.tracking.history import (
    QualityObservation,
    QualitySummary,
    SQLiteQualityHistory,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs/example.yaml"


def model(name, provider="p", version=None, cost=1.0, latency=10):
    return ModelMetadata(
        name=name,
        provider=provider,
        model=version or name,
        tier="simple",
        input_price_per_million=cost,
        output_price_per_million=cost,
        context_window=1000,
        latency_ms=latency,
        quality=0.99,
    )


def test_snapshot_identity_provenance_unknown_and_determinism():
    registry = ModelRegistry(
        [model("a"), model("b", provider="other", version="a", cost=2)]
    )
    analysis = analyze([ChatMessage(role="user", content="Hello")], ComplexityConfig())
    snapshot = {("other", "a"): QualitySummary(0.7, 2, ("human", "llm_judge"))}
    decision = select_model(
        analysis, registry, RoutingConstraints(), "quality", quality_history=snapshot
    )
    assert decision.selected_model == "b"
    provenance = decision.decision_metadata["quality_history"]
    assert provenance["a"]["mean_quality"] is None
    assert provenance["b"]["sample_count"] == 2
    assert provenance["b"]["methods"] == ["human", "llm_judge"]
    assert "not ground truth" in decision.reason
    assert (
        select_model(
            analysis, registry, RoutingConstraints(), "quality", quality_history={}
        ).selected_model
        == "a"
    )
    assert decision == select_model(
        analysis, registry, RoutingConstraints(), "quality", quality_history=snapshot
    )


def test_configured_history_is_task_specific_and_opt_in(tmp_path):
    config = load_config(CONFIG)
    config.router.objective = "quality"
    path = tmp_path / "history.db"
    history = SQLiteQualityHistory(path)
    history.record(
        QualityObservation(
            provider="mock",
            model_id="mock-balanced",
            task_type="general",
            quality=0.7,
            method="human",
        )
    )
    history.record(
        QualityObservation(
            provider="mock",
            model_id="mock-balanced",
            task_type="general",
            quality=0.9,
            method="rubric",
        )
    )
    history.record(
        QualityObservation(
            provider="mock",
            model_id="mock-powerful-old",
            task_type="general",
            quality=1.0,
            method="human",
        )
    )
    history.record(
        QualityObservation(
            provider="mock",
            model_id="mock-powerful",
            task_type="unrelated",
            quality=1.0,
            method="human",
        )
    )
    router = SmartRouter(config)
    default = router.route([{"role": "user", "content": "Hello"}])
    assert default.decision_metadata["quality_source"] == "model_metadata"
    config.router.quality_history.enabled = True
    config.router.quality_history.database_path = str(path)
    decision = router.route([{"role": "user", "content": "Hello"}])
    assert decision.selected_model == "balanced"
    history_meta = decision.decision_metadata["quality_history"]
    assert history_meta["balanced"]["sample_count"] == 2
    assert history_meta["balanced"]["mean_quality"] == pytest.approx(0.8)
    assert history_meta["balanced"]["methods"] == ["human", "rubric"]
    assert history_meta["powerful"]["mean_quality"] is None
    assert len(history.lookup("general")) == 2
    config.logging.enabled = True
    config.logging.database_path = str(tmp_path / "usage.db")
    router.completion([{"role": "user", "content": "Hello"}])
    recorded = router.usage_records()[0].attempts[0]
    assert recorded.model_id == "mock-balanced"
    assert (
        recorded.routing_metadata["quality_history"]["balanced"]
        == history_meta["balanced"]
    )


def test_weights_and_override_respect_filtering():
    registry = ModelRegistry([model("cheap"), model("good", cost=3)])
    analysis = analyze([ChatMessage(role="user", content="Hello")], ComplexityConfig())
    snapshot = {
        ("p", "cheap"): QualitySummary(0.1, 1, ("human",)),
        ("p", "good"): QualitySummary(0.9, 1, ("human",)),
    }
    constraints = RoutingConstraints()
    a = select_model(
        analysis,
        registry,
        constraints,
        quality_history=snapshot,
        weights={"quality": 3, "cost": 1, "latency": 0},
    )
    b = select_model(
        analysis,
        registry,
        constraints,
        quality_history=snapshot,
        weights={"quality": 1, "cost": 3, "latency": 0},
    )
    assert (a.selected_model, b.selected_model) == ("good", "cheap")
    assert (
        select_model(
            analysis, registry, constraints, model_override="good"
        ).selected_model
        == "good"
    )
    with pytest.raises(ValueError, match="eligible"):
        select_model(
            analysis,
            registry,
            RoutingConstraints(allowed_providers=[]),
            model_override="good",
        )
