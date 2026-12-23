# Benchmark results

## Do complexity tiers match prompt difficulty?

[`routing_eval.jsonl`](../datasets/routing_eval.jsonl) has 60 prompts labelled easy,
medium, or hard, written before the current scorer. The `dev` half was used during
design. The `holdout` half was scored once the design was fixed.

| Prompts | Previous scorer | Current scorer |
| --- | ---: | ---: |
| `dev` (30) | 10 | 30 |
| `holdout` (30), first run | 10 | 28 |
| `holdout` (30), now | 10 | 29 |

The previous scorer matched 10 of 30 because it put every easy and medium prompt in
the simple tier and never reached the complex tier. The first holdout run exposed a
bug, a phone number read as subtraction, which was then fixed. The last row is
therefore not a strictly unseen result.

On the 100-prompt [`sample_prompts.jsonl`](../datasets/sample_prompts.jsonl), the
current scorer matches 33 labels, up from 21. Its labels rank difficulty within each
task type (finding the smallest number divisible by 12 and 18 is "hard"), so close
agreement isn't expected, but 12 of its 31 hard prompts still score as simple. Most
are short logic puzzles or careful extraction with no telltale keywords. That is a
real limit of keyword rules.

The author of the scorer wrote these prompts and labels. They measure agreement on
difficulty, not whether the chosen model answers well.

```bash
smartroute bench tiers --tag holdout --config configs/example.yaml
smartroute bench tiers --dataset datasets/sample_prompts.jsonl --config configs/example.yaml
```

## Are follow-up messages recognized?

An independent review wrote 80 multi-turn cases without looking at the rules. On the first
run, 7 of 50 follow-ups were missed and 14 of 30 standalone messages were wrongly treated
as follow-ups. The rules were then improved using those cases, which now give 3 and 7.
Expect real accuracy to be closer to the first run. Most mistakes pick a stronger model
than needed rather than a weaker one.

## Illustrative cost simulation

These are simulated estimates, **not measured savings, quality, latency, or
charges**. The sample tasks, model names, and prices are synthetic and are not
representative of production traffic. No provider calls were made.

Inputs: [`sample_prompts.jsonl`](../datasets/sample_prompts.jsonl), canonical
validated dataset version
`sha256:b60b154ac1fb3a1be7b97988341ed4ab80eefd21933be110e2e975bd6e1a6cba`
(not a hash of the raw JSONL file);
[`example.yaml`](../configs/example.yaml), raw SHA-256
`a61d381404a9f3b62aeee754f5833f171b407c4d5726b010d6e65fd604df8b84`;
100 prompts; seed 42;
256 estimated output tokens per request; the configuration's default
constraints and complexity settings. Advanced routing uses the default
balanced objective and weights, with no historical-quality observations.

| Strategy | Estimated total cost, synthetic units | fast | balanced | powerful |
| --- | ---: | ---: | ---: | ---: |
| always_cheap | 0.006177300 | 100 | 0 | 0 |
| always_strong | 0.123546000 | 0 | 0 | 100 |
| random | 0.058411700 | 28 | 38 | 34 |
| complexity | 0.022265100 | 58 | 40 | 2 |
| advanced | 0.022265100 | 58 | 40 | 2 |

Cost alone can't rank these strategies: always_cheap is always cheapest. The question
is whether the money goes to the prompts that need it, which needs quality data.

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
