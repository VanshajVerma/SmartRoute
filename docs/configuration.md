# Configuration

Load YAML through `SmartRouter.from_config(path)` or `load_config(path)`.
[`configs/example.yaml`](../configs/example.yaml) is a working offline example
with fictional model IDs and prices.

Each model declares a unique `name`, provider, provider model ID (`model`),
complexity `tier`, input and output prices per million tokens, context window,
capabilities, and an optional `enabled` flag. The provider must be `mock`,
`openai`, or `ollama`, unless you pass a custom adapter with
`SmartRouter(config, providers={"name": adapter})`. Model prices must use a consistent
currency and be maintained by the operator. Recognized capability names include
`tool_use`, `structured_output`, and `multimodal`; selection can consider these
even where provider execution does not yet support the corresponding payload.

Router settings control the objective, heuristic weights and thresholds,
fallback attempts, estimated output-token budget, provider restrictions,
estimated cost limit, and latency limit. Unknown latency cannot satisfy a hard
latency limit. The request timeout is budgeted across attempts, but the
underlying HTTP client uses per-I/O timeouts rather than a hard wall-clock
deadline.

`router.fallback.enabled` turns on retries with another model after a temporary
failure. `max_attempts` counts the first call and defaults to 2. By default the first
attempt may use the whole `request_timeout_seconds`, so a provider that hangs leaves
no time for a fallback. Set `attempt_timeout_seconds` to cap each attempt:

```yaml
router:
  request_timeout_seconds: 120
  fallback:
    enabled: true
    max_attempts: 2
    attempt_timeout_seconds: 60
```

`router.retry.max_retries` (default 0) calls the *same* model again after a rate limit,
server error, or failed connection, before any fallback. Waits start at up to half a
second and double, or follow the provider's `Retry-After`. If a wait would exceed
`max_delay_seconds` (default 8) or the request deadline, SmartRoute gives up on that
model straight away. Timeouts aren't retried on the same model, because the first call
may still be running and billed. Retries count toward `max_total_attempts` and the cost
limit, but not toward `fallback.max_attempts`.

`constraints.expected_output_tokens` is used for cost estimates and is also sent to
the provider as the output cap. Reasoning models spend it on hidden reasoning too, so
give them a generous value.

When a cost limit is configured, each attempt reserves its estimated cost
against the remaining request budget. Actual charges can still exceed that
estimate because token counts and provider billing may differ.

`router.weights` controls balanced quality, cost, and latency weights.
`router.quality_history.enabled` opts into task-specific observations stored at
`router.quality_history.database_path`. The observations must be supplied by
the application; SmartRoute does not infer or automatically create scores.
`router.validation` is disabled by default and configures opt-in validation
and escalation. `router.max_total_attempts` caps all attempts.

Declare each referenced provider under `providers`. OpenAI credentials are
specified by an environment-variable *name* (`api_key_env`), never by a key
value in YAML. Ollama can use a configured local `base_url`. SQLite tracking is
disabled by default; enabling it stores request metadata and usage, not prompt
contents, unless `logging.log_prompts` is explicitly enabled. Prompt logging
does not redact credentials. `logging.retention_days` optionally removes old
request records on subsequent writes.
Historical quality observations have separate, explicitly invoked retention;
automatic request-record retention does not delete them.

The loader rejects malformed YAML, unknown fields, invalid thresholds or
weights, duplicate model names, and undeclared provider references. An eligible
selection is not guaranteed: missing capabilities, restrictive limits, or
unknown latency can leave no eligible models.

## Request logging

With `logging.enabled: true`, each request (success or failure) is written to
`logging.database_path` (`~` is expanded; the file is created with owner-only
permissions and uses SQLite WAL mode). Read records with
`router.usage_records()`, or page back from the newest with `limit` and `offset`. Rows
that can no longer be read are skipped with a warning, so a page may be short. If a record cannot be written after execution, a
warning naming only the exception type is logged and the response or original
error is still returned, so a logging problem never discards a paid response.
