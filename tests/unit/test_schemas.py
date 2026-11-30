"""Tests for validation of public routing contracts."""

import pytest
from pydantic import ValidationError

from smartroute.core.schemas import ComplexityConfig, RoutingConstraints


@pytest.mark.parametrize(
    "values",
    [
        {"simple_threshold": 0.8, "medium_threshold": 0.7},
        {"simple_threshold": float("nan")},
        {"weights": {"reasoning": 1.0}},
        {
            "weights": {
                "reasoning": -0.1,
                "coding": 0.2,
                "task": 0.2,
                "context": 0.2,
                "dependency": 0.2,
                "structural": 0.3,
            }
        },
    ],
)
def test_invalid_complexity_config_fails(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ComplexityConfig.model_validate(values)


def test_constraints_reject_nonfinite_cost() -> None:
    with pytest.raises(ValidationError):
        RoutingConstraints(max_cost_per_request=float("inf"))
