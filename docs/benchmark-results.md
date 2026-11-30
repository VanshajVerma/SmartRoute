# Illustrative offline simulation

These are simulated estimates, **not measured savings, quality, latency, or
charges**. The sample tasks, model names, and prices are synthetic and are not
representative of production traffic. No provider calls were made.

Inputs: [`sample_prompts.jsonl`](../datasets/sample_prompts.jsonl), canonical
validated dataset version
`sha256:b60b154ac1fb3a1be7b97988341ed4ab80eefd21933be110e2e975bd6e1a6cba`
(not a hash of the raw JSONL file);
[`example.yaml`](../configs/example.yaml), raw SHA-256
`beb8478af17d51bd7e1910372e9918729e764a5b2fc11be0642cfb11c5a6d368`;
100 prompts; seed 42;
256 estimated output tokens per request; the configuration's default
constraints and complexity settings. Advanced routing uses the default
balanced objective and weights, with no historical-quality observations.

| Strategy | Estimated total cost, synthetic units | fast | balanced | powerful |
| --- | ---: | ---: | ---: | ---: |
| always_cheap | 0.006177300 | 100 | 0 | 0 |
| always_strong | 0.123546000 | 0 | 0 | 100 |
| random | 0.058411700 | 28 | 38 | 34 |
| complexity | 0.006999300 | 97 | 3 | 0 |
| advanced | 0.006999300 | 97 | 3 | 0 |

Quality and live latency observations: **zero** for every strategy.
See [methodology](benchmarking.md) for limitations and replay requirements.

Reproduce from the repository root:

```python
from smartroute.benchmark import load_dataset, run_benchmark
from smartroute.config import load_config
from smartroute.models import ModelRegistry

config = load_config("configs/example.yaml")
report = run_benchmark(
    load_dataset("datasets/sample_prompts.jsonl"),
    ModelRegistry(config.models),
    constraints=config.router.constraints,
    complexity_config=config.router.complexity.to_engine_config(),
    seed=42,
    strategies=("always_cheap", "always_strong", "random", "complexity", "advanced"),
    baseline="always_cheap",
)
for result in report.results:
    print(
        result.strategy,
        result.metrics.total_simulated_cost,
        result.metrics.routing_distribution,
    )
```
