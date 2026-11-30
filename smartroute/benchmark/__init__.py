"""Offline, provider-independent benchmark contracts and entry points."""

from smartroute.benchmark.datasets import (
    Dataset,
    DatasetItem,
    DatasetMetadata,
    load_dataset,
)
from smartroute.benchmark.evaluator import (
    EvaluationResult,
    HistoricalQuality,
    ReplayObservation,
    evaluate_exact_match,
    evaluate_json_schema,
    evaluate_reference_similarity,
    exact_match,
    record_review,
)
from smartroute.benchmark.metrics import (
    AggregateMetrics,
    BenchmarkRecord,
    ComparisonMetrics,
    aggregate,
    compare,
    percentile,
)
from smartroute.benchmark.reports import report_html, report_json
from smartroute.benchmark.runner import (
    BenchmarkReport,
    HistoricalSnapshot,
    StrategyResult,
    run_benchmark,
)
from smartroute.benchmark.simulator import STRATEGIES, Strategy

__all__ = [
    "AggregateMetrics",
    "BenchmarkRecord",
    "BenchmarkReport",
    "ComparisonMetrics",
    "Dataset",
    "DatasetItem",
    "DatasetMetadata",
    "EvaluationResult",
    "HistoricalQuality",
    "HistoricalSnapshot",
    "ReplayObservation",
    "STRATEGIES",
    "Strategy",
    "StrategyResult",
    "aggregate",
    "compare",
    "evaluate_exact_match",
    "evaluate_json_schema",
    "evaluate_reference_similarity",
    "exact_match",
    "load_dataset",
    "percentile",
    "report_html",
    "report_json",
    "record_review",
    "run_benchmark",
]
