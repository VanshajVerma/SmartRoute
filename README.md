# SmartRoute

SmartRoute is an early-stage, open-source Python project for explainable,
complexity-aware LLM routing and reproducible benchmarking. It currently
supports deterministic, offline dry-run routing and text completion through
mock, OpenAI, and Ollama providers, plus offline benchmark simulation and
replay, a developer CLI, and an authenticated local HTTP API.

## Installation and development

Requirements: Git, Python 3.12 or newer and
[uv](https://docs.astral.sh/uv/). Clone the repository to obtain the sample
configuration and dataset, then install and run the offline quickstart:

```bash
git clone https://github.com/VanshajVerma/SmartRoute.git
cd SmartRoute
uv sync --locked
uv run python examples/quickstart.py
uv run smartroute route --dry-run "Explain binary search" --config configs/example.yaml
uv run smartroute bench run --config configs/example.yaml --dataset datasets/sample_prompts.jsonl
```

For development, also run:

```bash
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

## Completion

The bundled configuration uses a deterministic mock provider:

```python
from smartroute import SmartRouter

router = SmartRouter.from_config("configs/example.yaml")
response = router.completion([{"role": "user", "content": "Hello"}])
print(response.content, response.routing.reason, response.usage.estimated_cost)
```

For requests with multiple attempts, `response.usage` describes the selected
response; `response.aggregate_usage` and `response.attempts` describe the
whole request. Unknown usage remains unknown rather than being treated as zero.

For OpenAI, declare an `openai` provider with an `api_key_env` containing the
environment-variable name and provide model metadata and current prices; never
put the key itself in YAML. Ollama uses an OpenAI-compatible local endpoint.
Execution only supports text messages; tool calls and multimodal payloads are
not yet supported. Structured-output execution supports JSON-object mode, not
YAML, XML, CSV, or application-schema validation. When JSON is requested
without mentioning it in the messages, SmartRoute adds a system instruction
and includes it in routing estimates. Pre-execution cost is an estimate, not
actual spending. Fallbacks are disabled by default; when enabled, only
recoverable failures are retried against other eligible models, within the
configured attempt limit. Each attempt receives the remaining request-timeout
budget; the underlying HTTP client's timeout is not a hard wall-clock deadline.

## Usage tracking

SQLite tracking is disabled by default. To enable it, set `logging.enabled`
and optionally `logging.database_path` in the YAML configuration; use
`router.usage_records()` to inspect persisted successes and failures. Records
contain a request ID, selection metadata, latency, and usage where available.
Prompt text and provider error messages are not stored by default.
`logging.retention_days` optionally removes older records on subsequent writes.
Storage errors are propagated, including errors after a provider call has
already completed; retrying the request can therefore incur additional costs.

The pre-execution estimate and usage-based cost (calculated using reported
tokens and configured prices) are estimates, not an invoice. `actual_cost`
remains unknown unless a provider reports it. Only enable `logging.log_prompts`
if storing full message contents is appropriate; no automatic secret redaction
is provided, so never put credentials in prompts.

## SmartBench

The bundled 100-prompt dataset supports reproducible offline strategy
comparisons, with optional replay of separately supplied observations.
Simulation costs are estimates and do not measure quality or live latency.
See [benchmarking methodology and usage](docs/benchmarking.md) and
[illustrative, reproducible simulation results](docs/benchmark-results.md).

## CLI and HTTP API

The CLI can initialize an offline mock configuration, inspect models, analyze
prompts, preview routing, and run offline benchmarks. The HTTP API reuses the
same router and requires an explicit configuration and bearer key. See the
[CLI and API guide](docs/interfaces.md) for commands, the supported
OpenAI-compatible subset, and local deployment security.

## Configuration

[`configs/example.yaml`](configs/example.yaml) is a working offline example.
Model identifiers and policies are examples, not recommendations. For live
integrations, credentials belong in environment variables, never in the YAML
file; see [`.env.example`](.env.example). No API keys are needed for the checks.

## Architecture and roadmap

The package separates request analysis, complexity scoring, model metadata,
selection, configuration, provider execution, and usage tracking. SmartBench
reuses the core routing and registry components.

See the [architecture](docs/architecture.md),
[configuration](docs/configuration.md), and
[routing strategies](docs/routing-strategies.md) documentation. See also
[provider integration](docs/providers.md),
[contributing](CONTRIBUTING.md), and [release preparation](docs/releasing.md).

The project is licensed under the [MIT License](LICENSE).
