"""Keep the published simulation reproducible and accurately labeled."""

import pytest

from smartroute.benchmark import load_dataset, run_benchmark
from smartroute.config import load_config
from smartroute.models import ModelRegistry


def test_published_offline_simulation() -> None:
    config = load_config("configs/example.yaml")
    report = run_benchmark(
        load_dataset("datasets/sample_prompts.jsonl"),
        ModelRegistry(config.models),
        constraints=config.router.constraints,
        complexity_config=config.router.complexity.to_engine_config(),
        seed=42,
        strategies=(
            "always_cheap",
            "always_strong",
            "random",
            "complexity",
            "advanced",
        ),
        baseline="always_cheap",
    )
    assert report.dataset_version == (
        "sha256:b60b154ac1fb3a1be7b97988341ed4ab80eefd21933be110e2e975bd6e1a6cba"
    )
    assert report.dataset_size == 100
    expected = [
        (0.0061773, {"fast": 100}),
        (0.123546, {"powerful": 100}),
        (0.0584117, {"balanced": 38, "fast": 28, "powerful": 34}),
        (0.0222651, {"balanced": 40, "fast": 58, "powerful": 2}),
        (0.0222651, {"balanced": 40, "fast": 58, "powerful": 2}),
    ]
    for result, (cost, distribution) in zip(report.results, expected, strict=True):
        assert result.metrics.total_simulated_cost == pytest.approx(cost, abs=1e-10)
        assert result.metrics.routing_distribution == distribution
        assert result.metrics.quality_count == result.metrics.latency_count == 0
