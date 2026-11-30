# SmartRoute

SmartRoute is an early-stage, open-source Python project for explainable,
complexity-aware LLM routing and reproducible benchmarking. It currently
supports deterministic, offline dry-run routing. Provider execution,
benchmarking, the CLI, and the HTTP API are not implemented yet.

## Development setup

Requirements: Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run python -c "import smartroute"
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy smartroute
```

`uv sync` installs the project in editable mode and includes the development
dependencies. The checked-in lockfile makes the development environment
reproducible.

## Dry-run routing

```python
from smartroute import SmartRouter

router = SmartRouter.from_config("configs/example.yaml")
decision = router.route([{"role": "user", "content": "Explain binary search."}])
print(decision.selected_model, decision.reason)
```

Dry runs do not contact providers or need API keys. Token counts and costs
are estimates; the example configuration uses fictional models and prices.
The heuristic token estimate is not a provider tokenizer and can underestimate
actual usage; an eligible model may still reject an oversized request.
The balanced objective prefers the nearest eligible complexity tier at or above
the request tier, falling back to the highest available lower tier. Cost,
quality, and latency objectives rank across all eligible tiers.

## Configuration

[`configs/example.yaml`](configs/example.yaml) is a working offline example.
Model identifiers and policies are examples, not recommendations. For future
live integrations, credentials belong in environment variables, never in the
YAML file; see
[`.env.example`](.env.example). No API keys are needed for the current checks.

## Architecture and roadmap

The package separates request analysis, complexity scoring, model metadata,
selection, and configuration. Future provider execution and usage tracking
will remain independent, and SmartBench will reuse the routing components.

The project is licensed under the [MIT License](LICENSE).
