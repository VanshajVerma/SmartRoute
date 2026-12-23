# CLI and local HTTP API

## CLI

The CLI operates offline. It never executes a provider, including in
benchmarks. `init` creates a mock-provider configuration in the current
directory; it refuses to overwrite a file unless `--force` is provided.

```bash
smartroute init
smartroute config validate
smartroute models list
smartroute models validate
smartroute analyze "Explain binary search"
smartroute route "Explain binary search"
smartroute bench run --dataset datasets/sample_prompts.jsonl
smartroute bench compare --strategies static,complexity --dataset datasets/sample_prompts.jsonl --output comparison.json
smartroute bench report --input comparison.json --format html
smartroute bench tiers --dataset datasets/routing_eval.jsonl
```

`route` prints a short summary; add `--json` for the full decision. `bench tiers`
compares predicted complexity with a dataset's difficulty labels.

Commands accept `--config` to select another YAML file. `models validate`
checks metadata and references offline; it does not check connectivity.
Command-line prompts may be visible to other local processes or saved in shell
history; use only non-sensitive prompts with the CLI.
Benchmark `static` means `always_cheap`, and the first comparison strategy is
the baseline. Benchmark output is simulated and does not measure quality or
live latency. The CLI does not load configured quality history for simulations;
use the Python benchmark API with explicit snapshots for those comparisons.
Output commands protect input files and require `--force` to replace an
existing regular file. Run `smartroute COMMAND --help` for options.

## Starting the API

The API is intended for local, trusted use. It requires a bearer key and an
explicit config path, and the `server` extra (see the
[README](../README.md); a source checkout with `uv sync` already has it). It does not supply either by default. Generate a
high-entropy key and keep it out of source control and shell history.

```bash
export SMARTROUTE_CONFIG=configs/example.yaml
export SMARTROUTE_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uv run uvicorn smartroute.api:create_app_from_env --factory --host 127.0.0.1 --port 8000
```

In another terminal with the same key exported, this example supplies the
header on standard input rather than as a command-line argument:

```bash
printf 'header = "Authorization: Bearer %s"\n' "$SMARTROUTE_API_KEY" | curl --config - http://127.0.0.1:8000/health
```

The key must contain 16–1000 visible ASCII bytes. Treat environment variables
and process access as sensitive; other local processes with sufficient
permissions may be able to read them. All endpoints, including health, require
the bearer key. There is no built-in TLS or sustained rate limiting. Bind to
loopback and restrict local access; a network deployment needs TLS, stronger
authentication, rate limiting, and resource controls at a trusted proxy.
Use a distinct API bearer key, not a provider credential. Never expose
provider credentials or private prompts in command arguments.

## HTTP contract

All errors use `{"error":{"code":"...","message":"..."}}`; details and
provider exception text are not returned. Requests are limited to 256 KiB,
64 messages, 16,384 characters per message, 32 concurrent requests and a
configured maximum of 4,096 output tokens. A slow request body times out after
10 seconds. These limits are not a substitute for deployment-level controls.

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Health status. |
| `GET /v1/models` | Enabled model aliases allowed by provider policy. |
| `POST /v1/analyze` | Analyze `messages` without calling a provider. |
| `POST /v1/route` | Preview a routing decision without calling a provider. |
| `POST /v1/chat/completions` | Execute a text completion. |
| `GET /v1/metrics` | Process-local counts of accepted authenticated HTTP attempts and errors, excluding the current metrics request; not billing metrics. |

Analysis and route requests accept `messages` and optional boolean
`requires_tool_use`, `requires_structured_output`, and `requires_multimodal`;
route additionally accepts `model_override`. The chat endpoint supports only
`model` (`"auto"` or an explicit configured alias), text `messages` with
`system`, `user`, or `assistant` roles, `temperature`, `max_tokens` or
`max_completion_tokens`, `stream`, and `stream_options.include_usage`. An output
limit can lower the configured `expected_output_tokens` but not raise it. All other
parameters, tool calls, and multimodal content are rejected.

Streams use OpenAI's server-sent event format. A failure before the first text gets a
normal error status. A later failure is sent as a `data: {"error": ...}` event, and the
stream ends without `[DONE]`.
 The response includes a single choice; `finish_reason` is `stop` or `length`
when the provider reports one, otherwise null, and token counts may be null. This is a limited OpenAI-compatible subset, not
full OpenAI compatibility.

Completion can invoke a paid provider. Request limits and estimated budgets do
not guarantee actual charges or a hard wall-clock deadline. Validation-based
escalation requires an application-supplied Python validator, so the API
refuses to start when `router.validation.enabled` is true. SQLite prompt logging remains disabled
unless explicitly configured and has no automatic secret redaction.
