"""Advanced versus heuristic comparison with a captured immutable snapshot."""

from smartroute.benchmark import (
    Dataset,
    DatasetItem,
    DatasetMetadata,
    HistoricalSnapshot,
    report_html,
    report_json,
    run_benchmark,
)
from smartroute.models import ModelMetadata, ModelRegistry


def test_same_dataset_snapshot_reproduces_advanced_vs_heuristic():
    dataset = Dataset(
        metadata=DatasetMetadata(name="fixture"),
        items=[
            DatasetItem(id="1", prompt="Hello", task_type="general"),
            DatasetItem(id="2", prompt="Hello again", task_type="general"),
        ],
    )
    models = ModelRegistry(
        [
            ModelMetadata(
                name=name,
                provider="mock",
                model=version,
                tier="simple",
                input_price_per_million=cost,
                output_price_per_million=cost,
                context_window=1000,
            )
            for name, version, cost in [("cheap", "v1", 1), ("good", "v2", 3)]
        ]
    )
    history = [
        HistoricalSnapshot(
            task_type="general",
            provider="mock",
            model_id="v1",
            mean_quality=0.1,
            sample_count=2,
            methods=("human",),
        ),
        HistoricalSnapshot(
            task_type="general",
            provider="mock",
            model_id="v2",
            mean_quality=0.9,
            sample_count=3,
            methods=("rubric",),
        ),
    ]
    options = dict(
        strategies=("complexity", "advanced"),
        baseline="complexity",
        advanced_weights={"quality": 4, "cost": 1, "latency": 0},
        advanced_history=history,
    )
    first = run_benchmark(dataset, models, **options)
    assert report_json(first) == report_json(run_benchmark(dataset, models, **options))
    heuristic, advanced = first.results
    assert [r.model for r in heuristic.records] == ["cheap", "cheap"]
    assert [r.model for r in advanced.records] == ["good", "good"]
    assert [r.eligible_models for r in heuristic.records] == [
        r.eligible_models for r in advanced.records
    ]
    assert all(r.quality is None and r.latency_ms is None for r in advanced.records)
    assert first.advanced_history == history
    assert first.advanced_history_enabled
    assert "Advanced" in report_html(first)
