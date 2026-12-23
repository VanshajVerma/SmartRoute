# Benchmarking methodology

SmartBench compares strategies against the same versioned JSONL dataset,
configured model metadata, output-token estimate, and eligibility constraints.
The bundled dataset is a small, illustrative set of synthetic tasks; it is not
a representative evaluation of production traffic.

Simulation is offline: it estimates routing and costs from prompt features and
configured prices. It does not execute models, measure latency, or establish
response quality. Replay uses explicitly supplied historical model outcomes;
missing outcomes must remain missing rather than being treated as measured
successes or failures. Costs based on configured prices are estimates, not
invoices.

Random routing uses a recorded seed for reproducibility. The oracle baseline
uses retrospective ground-truth outcomes and cannot be deployed as a routing
strategy. Comparisons are meaningful only when input datasets, model eligibility,
output constraints, pricing snapshots, and evaluation settings are consistent.
Record model versions and evaluation procedures when preparing replay data.
Do not treat LLM-judge scores as ground truth or imply that a simulated
improvement is a measured saving.

## Run a local simulation

```python
from pathlib import Path

from smartroute.benchmark.datasets import load_dataset
from smartroute.benchmark.reports import report_html
from smartroute.benchmark.runner import run_benchmark
from smartroute.config import load_config
from smartroute.models import ModelRegistry

dataset = load_dataset("datasets/sample_prompts.jsonl")
config = load_config("configs/example.yaml")
report = run_benchmark(
    dataset,
    ModelRegistry(config.models),
    constraints=config.router.constraints,
    complexity_config=config.router.complexity.to_engine_config(),
    seed=42,
)
Path("smartbench-report.html").write_text(report_html(report), encoding="utf-8")
```

The report includes the dataset content hash, model and price snapshot,
constraints, seed, assumptions, and coverage counts. HTML reports are
self-contained and contain no scripts. Supply reviewed replay observations separately;
the sample dataset does not contain model outcomes.
Reports include caller-supplied metadata, model names and evaluation settings.
Do not put prompts, credentials, or other sensitive information in those fields.

To compare advanced and heuristic routing, include both `"advanced"` and
`"complexity"` in `strategies`, select one of them as `baseline`, and pass
`advanced_objective`, `advanced_weights`, and explicit `HistoricalSnapshot`
records as needed. The report retains the supplied policy and history snapshot;
it never reads a mutable quality database implicitly.

Evaluation helpers provide exact match, validation against a trusted Pydantic
schema, character-level reference similarity, and recording of caller-supplied
human, rubric, code-test, or LLM-judge outcomes. Reference similarity is not a
measure of factuality. SmartBench does not execute generated code or call a
judge; those evaluations must be performed separately.
