# SmartRoute

[![Tests](https://github.com/VanshajVerma/SmartRoute/actions/workflows/tests.yml/badge.svg)](https://github.com/VanshajVerma/SmartRoute/actions/workflows/tests.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Send each LLM request to the cheapest model that can handle it, and see why.**

Most requests don't need your most expensive model, but some do. SmartRoute scores
how demanding a prompt is, rules out models that can't serve it, picks one of the
rest, and explains the choice. Scoring is a set of local rules: no extra model
call, no training data, and the same prompt always gets the same answer.

```console
$ smartroute route "What is the capital of France?" -c configs/example.yaml
Model       fast (mock)
Complexity  simple (0.05)
...

$ smartroute route "Prove that there are infinitely many primes congruent to 3 mod 4." -c configs/example.yaml
Model       powerful (mock)
Complexity  complex (0.76)
Signals     reasoning 0.70, task 0.70
Est. cost   0.001068
Why         Request scored complex (0.76; strongest signals: reasoning, task). Selected powerful (complex tier) for the balanced objective from 3 eligible model(s), at an estimated cost of 0.001068.
```

Use it as a Python library, a command-line tool, or a local HTTP API. It works with
OpenAI, OpenAI-compatible endpoints, Ollama, and your own adapters.

> **Status: v1.0.0, the first release.** The Ollama adapter has been run against live local
> models. The OpenAI adapter is tested only against simulated responses so far. Costs are estimates from the prices you configure.

## Quickstart (no API key needed)

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/VanshajVerma/SmartRoute.git
cd SmartRoute
uv sync --locked
uv run python examples/quickstart.py
```

To use it in your own project, install it from GitHub. Add the `server` extra if you
want the HTTP API:

```bash
uv add "smartroute[server] @ git+https://github.com/VanshajVerma/SmartRoute@v1.0.0"
```

The quickstart uses [`configs/example.yaml`](configs/example.yaml), which defines three fake
models backed by a built-in mock provider, so nothing leaves your machine.

## How routing works

```mermaid
flowchart LR
    A[Request] --> B[Analyze<br/>score complexity]
    B --> C[Filter<br/>capabilities, context,<br/>cost, latency, provider]
    C --> D[Select<br/>by objective]
    D --> E[Call provider]
    E -- temporary failure --> D
    E -- your validator<br/>rejects the answer --> D
    E --> F[Response +<br/>explanation]
```

1. **Analyze:** estimate tokens and score reasoning, coding, task, context,
   constraint, and output-structure signals from 0 to 1. A short follow-up such as
   "continue" keeps the difficulty of the request it refers to.
2. **Filter:** drop models that are disabled, lack a required capability, have too
   small a context window, or break a cost, latency, or provider limit.
3. **Select:** choose by objective: `balanced`, `cost`, `quality`, or `latency`.
4. **Execute:** call the provider. You can turn on fallback to another model after a
   temporary failure, retries of the same model, and escalation to a stronger one when your own validator
   rejects an answer.

Fallback, retries, escalation, request logging, and quality history are all **off by
default**. Prompts are never stored unless you opt in.

## Does the scoring work?

[`routing_eval.jsonl`](datasets/routing_eval.jsonl) has 60 prompts labelled easy,
medium, or hard. Half were used to design the scorer; the other half were scored only
after the design was fixed. On that second half:

| Label | → simple | → medium | → complex |
| --- | ---: | ---: | ---: |
| easy | 10 | 0 | 0 |
| medium | 1 | 9 | 0 |
| hard | 0 | 0 | 10 |

That is 29 of 30. The first run scored 28, and one bug it exposed was then fixed.
Reproduce it with `uv run smartroute bench tiers --tag holdout -c configs/example.yaml`.

Read this as a sanity check, not proof. The set is small, in English, and labelled by
the scorer's author, and it measures prompt difficulty rather than answer quality.
The rules match English keywords, so a hard question in plain words can score too low.
[Benchmark results](docs/benchmark-results.md) covers the details, including a
dataset where agreement is much weaker. Test on your own traffic before relying on it.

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

# Or read the text as it arrives.
for text in router.stream(messages):
    print(text, end="", flush=True)
```

In async code, use `await router.acompletion(messages)` or
`async for text in router.astream(messages)`. See
[providers and execution](docs/providers.md) for retries, timeouts, and early exit.

## Use it from the command line

The CLI never calls a model provider.

```bash
uv run smartroute route "Explain binary search" --config configs/example.yaml
uv run smartroute analyze "Explain binary search" --config configs/example.yaml

# Compare the cost of routing strategies, then build an HTML report.
uv run smartroute bench compare --strategies always_strong,always_cheap,complexity \
    --config configs/example.yaml --output comparison.json
uv run smartroute bench report --input comparison.json --format html
```

Run `uv run smartroute --help` to see every command.

## Run the HTTP API

```bash
export SMARTROUTE_CONFIG=configs/example.yaml
export SMARTROUTE_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run uvicorn smartroute.api:create_app_from_env --factory --host 127.0.0.1 --port 8000
```

For text chat you can point the OpenAI client at it:

```py
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1", api_key=os.environ["SMARTROUTE_API_KEY"]
)
reply = client.chat.completions.create(
    model="auto",  # or a model name from your config
    messages=[{"role": "user", "content": "Explain binary search."}],
)
print(reply.model, reply.choices[0].message.content)
```

Streaming, `temperature`, and `max_tokens` work too. Tools, images, and other settings
are rejected. The API is meant for local use; see the
[CLI and API guide](docs/interfaces.md) before exposing it to a network.

## Use real models

1. Copy [`configs/openai.example.yaml`](configs/openai.example.yaml) and check the
   model IDs and prices against your provider's current price list.
2. Export your key: `export OPENAI_API_KEY=sk-...`. Never put keys in YAML.
3. Point the router, CLI (`--config`), or API (`SMARTROUTE_CONFIG`) at your file.

For local models, see [Ollama setup](docs/providers.md#ollama).

## Documentation

| Topic | Guide |
| --- | --- |
| Configuration reference | [docs/configuration.md](docs/configuration.md) |
| Scoring, quality history, and escalation | [docs/routing-strategies.md](docs/routing-strategies.md) |
| Providers and execution | [docs/providers.md](docs/providers.md) |
| CLI and HTTP API, including security | [docs/interfaces.md](docs/interfaces.md) |
| Benchmark method and results | [docs/benchmarking.md](docs/benchmarking.md), [docs/benchmark-results.md](docs/benchmark-results.md) |
| Architecture | [docs/architecture.md](docs/architecture.md) |

## Contributing

Bug reports and focused pull requests are welcome; start with
[CONTRIBUTING.md](CONTRIBUTING.md). Prompts that route to the wrong tier are
especially useful. Report security problems as described in [SECURITY.md](SECURITY.md).

## License

[MIT](LICENSE)
