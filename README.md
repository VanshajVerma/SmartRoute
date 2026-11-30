# SmartRoute

SmartRoute is an early-stage, open-source Python project for explainable,
complexity-aware LLM routing and reproducible benchmarking. The repository
currently contains only the Phase 0 engineering foundation: routing,
providers, configuration loading, benchmarking, the CLI, and the HTTP API are
not implemented yet.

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

## Configuration

[`configs/example.yaml`](configs/example.yaml) illustrates the intended
configuration shape; it is not yet loadable or validated. Model identifiers
and policies are examples, not recommendations. For future live integrations,
credentials belong in environment variables, never in the YAML file; see
[`.env.example`](.env.example). No API keys are needed for the current checks.

## Architecture and roadmap

The package will separate request analysis, complexity scoring, policy, model
selection, provider execution, and usage tracking. SmartBench will reuse the
routing components rather than duplicate them. These modules will be added
when their implementation phases begin, not as empty placeholders.

The project is licensed under the [MIT License](LICENSE).
