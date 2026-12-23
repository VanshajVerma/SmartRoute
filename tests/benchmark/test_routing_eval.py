"""Keep complexity tiers aligned with labelled prompt difficulty."""

import pytest

from smartroute.benchmark import load_dataset
from smartroute.core.analyzer import analyze
from smartroute.core.schemas import ChatMessage, ComplexityConfig

TIERS = {"easy": 0, "medium": 1, "hard": 2}
PREDICTED = {"simple": 0, "medium": 1, "complex": 2}


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_tiers_track_labelled_difficulty(split: str) -> None:
    items = [
        item
        for item in load_dataset("datasets/routing_eval.jsonl").items
        if split in item.tags
    ]
    assert len(items) == 30
    errors = []
    for item in items:
        result = analyze(
            [ChatMessage(role="user", content=item.prompt)],
            ComplexityConfig(),
            context_window=32_768,
        )
        assert item.difficulty is not None
        errors.append(PREDICTED[result.complexity_tier] - TIERS[item.difficulty])
    # Sending a hard prompt to the cheapest tier is the failure that matters most.
    assert min(errors) >= -1
    assert max(errors) <= 1
    assert errors.count(0) >= 27
