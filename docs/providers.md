# Providers and execution

`SmartRouter.route()` only previews a decision and never contacts a provider.
`SmartRouter.completion()` calls the selected provider.

## Mock

The `mock` provider returns deterministic text and needs no network or
credentials. [`configs/example.yaml`](../configs/example.yaml) uses it.

## OpenAI

Start from [`configs/openai.example.yaml`](../configs/openai.example.yaml).
Each model needs `provider: openai`, and the file needs a `providers.openai`
entry. `api_key_env` is the **name** of the environment variable that holds the
key (default `OPENAI_API_KEY`). Never put the key itself in YAML, prompts,
logs, or source control. Check the model IDs, context windows, capabilities,
and prices against OpenAI's current documentation. SmartRoute uses the prices
only for estimates.

`base_url` may point at another OpenAI-compatible endpoint. It must be an HTTP(S)
URL without embedded credentials or a query string.

## Ollama

Use `provider: ollama` and declare `providers.ollama`. The default endpoint is
`http://localhost:11434/v1`; set `base_url` to override it. Pull the model in
Ollama first (for example `ollama pull llama3.2`) and use its name as `model`.
Set prices to `0` if you only want routing by tier and capability.

## What execution supports

- Text messages with `system`, `user`, and `assistant` roles.
- JSON-object mode via `requires_structured_output=True`. If no message
  mentions JSON, SmartRoute adds a system instruction asking for a JSON object
  and includes it in routing estimates. Output is not validated against a schema.
- Not supported: tool calls, images/audio, and streaming.

## Usage and cost

`response.usage` describes the returned response. With fallback or escalation,
`response.aggregate_usage` and `response.attempts` cover the whole request.
Unknown token counts or costs stay `None` and are never treated as zero. Costs
come from configured prices and are estimates, not invoices.

If a model spends the whole output cap without writing any text, SmartRoute raises a
`ProviderError` rather than returning an empty answer. Raise
`router.constraints.expected_output_tokens` if you see it.

## Failures, fallback, and timeouts

Authentication errors and invalid requests never trigger fallback. When
`router.fallback.enabled` is true, only temporary failures (rate limits,
timeouts, 5xx, unavailable model) are retried on another eligible model.
Retries respect provider restrictions, attempt limits, and the estimated cost
cap. Each attempt gets the time remaining in `router.request_timeout_seconds`,
capped by `router.fallback.attempt_timeout_seconds` when that is set. Set it if you
want a fallback after a timeout; otherwise a hung first attempt can use all the time.
The HTTP client enforces timeouts per I/O operation, so this is not a hard
wall-clock deadline.

The project's tests mock all providers; they make no live calls.
