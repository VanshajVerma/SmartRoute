"""Transparent, configurable scoring for normalized request signals."""

import math
from typing import Literal

from smartroute.core.schemas import ComplexityConfig

SIGNAL_NAMES = (
    "reasoning",
    "coding",
    "task",
    "context",
    "dependency",
    "structural",
)


def score_complexity(signals: dict[str, float], config: ComplexityConfig) -> float:
    """Return the weighted mean of all six signals, validating the inputs."""
    missing_signals = set(SIGNAL_NAMES) - signals.keys()
    missing_weights = set(SIGNAL_NAMES) - config.weights.keys()
    extra_weights = config.weights.keys() - set(SIGNAL_NAMES)
    if missing_signals or missing_weights or extra_weights:
        raise ValueError(
            "Invalid complexity inputs: "
            f"missing signals={sorted(missing_signals)}, "
            f"missing weights={sorted(missing_weights)}, "
            f"unknown weights={sorted(extra_weights)}"
        )

    weights = [config.weights[name] for name in SIGNAL_NAMES]
    values = [signals[name] for name in SIGNAL_NAMES]
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError("Complexity signals must be finite values between 0 and 1")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights):
        raise ValueError("Complexity weights must be finite and non-negative")
    total_weight = math.fsum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Complexity weights must have a positive finite sum")
    return min(
        1.0,
        math.fsum(
            value * (weight / total_weight)
            for value, weight in zip(values, weights, strict=True)
        ),
    )


def complexity_tier(
    score: float, config: ComplexityConfig
) -> Literal["simple", "medium", "complex"]:
    """Apply inclusive simple and medium upper boundaries."""
    simple = config.simple_threshold
    medium = config.medium_threshold
    if not 0 <= simple <= medium <= 1:
        raise ValueError(
            "Complexity thresholds must satisfy 0 <= simple <= medium <= 1"
        )
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Complexity score must be finite and between 0 and 1")
    if score <= simple:
        return "simple"
    if score <= medium:
        return "medium"
    return "complex"
