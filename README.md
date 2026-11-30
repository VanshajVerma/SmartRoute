# SmartRoute

**Send each LLM request to the cheapest model that can handle it, and see why.**

SmartRoute scores a prompt's complexity, removes models that can't serve it
(missing capabilities, too-small context window, blocked provider, over your
cost or latency limit), and picks the best remaining model for your objective.
Every decision includes a plain-language explanation.

It includes a Python SDK, a CLI, a local HTTP API, and an offline benchmark
tool (SmartBench) for comparing routing strategies.

> **Status: v0.1.0, early stage.** The test suite runs entirely offline. The
> OpenAI and Ollama adapters are covered by mocked tests, not live calls.
> All costs are estimates calculated from the prices in your configuration.

## Quickstart (no API key needed)

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/VanshajVerma/SmartRoute.git
cd SmartRoute
uv sync --locked
uv run python examples/quickstart.py
```

This uses [`configs/example.yaml`](configs/example.yaml), which defines three
fake models backed by a built-in mock provider, so nothing leaves your machine.

## Use it from Python

```python
from smartroute import SmartRouter

router = SmartRouter.from_config("configs/example.yaml")
messages = [{"role": "user", "content": "Explain binary search."}]

# Preview the decision without calling any model.
decision = router.route(messages)
print(decision.selected_model, "-", decision.reason)

# Route and execute.
response = router.completion(messages)
print(response.content)
print(response.usage.estimated_cost)
```

## Use it from the command line

```bash
uv run smartroute analyze "Explain binary search" --config configs/example.yaml
uv run smartroute route --dry-run "Explain binary search" --config configs/example.yaml

# Compare strategies on the bundled 100-prompt dataset, then open the HTML report.
uv run smartroute bench compare --strategies static,complexity \
    --config configs/example.yaml --output comparison.json
uv run smartroute bench report --input comparison.json --format html
```

Run `uv run smartroute --help` to see every command. The CLI never calls a
model provider.

## Run the HTTP API

```bash
export SMARTROUTE_CONFIG=configs/example.yaml
export SMARTROUTE_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run uvicorn smartroute.api:create_app_from_env --factory --host 127.0.0.1 --port 8000
```

Every request needs `Authorization: Bearer $SMARTROUTE_API_KEY`. For example,
`POST /v1/chat/completions` with `{"model": "auto", "messages": [...]}`
routes and executes a request. The API supports a small, documented subset of
the OpenAI API (no streaming or tools), and is meant for local use. See the
[CLI and API guide](docs/interfaces.md).

## Use real models

1. Copy [`configs/openai.example.yaml`](configs/openai.example.yaml) and check
   the model IDs and prices against your provider's current price list.
2. Export your key: `export OPENAI_API_KEY=sk-...`. Never put keys in YAML.
3. Point the router, CLI (`--config`), or API (`SMARTROUTE_CONFIG`) at your
   file.

For local models, see [Ollama setup](docs/providers.md).

## How routing works

1. **Analyze:** estimate tokens and score complexity from reasoning, coding,
   context, and structure signals.
2. **Filter:** drop disabled models and any model without the required
   capabilities or context window, or that breaks a provider, cost, or latency
   limit.
3. **Select:** pick a model by objective (`balanced`, `cost`, `quality`, or
   `latency`) with deterministic tie-breaking.
4. **Execute (optional):** call the provider. Optional fallback to another
   model on a temporary failure, and optional escalation to a stronger model
   when your validator rejects an answer.

Fallback, escalation, request logging, and quality history are all **off by
default**. Prompts are never stored unless you opt in.

## Documentation

| Topic | Guide |
| --- | --- |
| Configuration reference | [docs/configuration.md](docs/configuration.md) |
| Routing, quality history, and escalation | [docs/routing-strategies.md](docs/routing-strategies.md) |
| Providers (OpenAI, Ollama) and execution | [docs/providers.md](docs/providers.md) |
| CLI and HTTP API, including security | [docs/interfaces.md](docs/interfaces.md) |
| Benchmark methodology | [docs/benchmarking.md](docs/benchmarking.md) |
| Sample benchmark results (simulated) | [docs/benchmark-results.md](docs/benchmark-results.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |
| Contributing and releasing | [CONTRIBUTING.md](CONTRIBUTING.md), [docs/releasing.md](docs/releasing.md) |

## License

[MIT](LICENSE)
