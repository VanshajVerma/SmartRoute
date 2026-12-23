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
- `max_output_tokens` and `temperature` per request. Some reasoning models reject
  `temperature`; that surfaces as an `InvalidRequestProviderError`.
- Not supported: tool calls and images/audio.

## Streaming

```python
from smartroute import SmartRouter

router = SmartRouter.from_config("configs/example.yaml")
with router.stream([{"role": "user", "content": "Explain binary search."}]) as stream:
    for text in stream:
        print(text, end="")
print(stream.response.usage)
```

The request starts at the first read. Retries and fallback apply only until the first
text arrives; after that, a failure is raised, because a different model can't continue
the reply. Use `with` or `close()` if you might stop early, so the provider request ends
and usage is recorded. Validation needs the whole answer and can't be combined with
streaming.

A custom adapter that only implements `completion()` still works: its reply arrives as
one part. Override `stream()` to yield `StreamChunk` objects as they arrive.

## Async

`aroute`, `acompletion`, and `astream` run the same code in worker threads, so they don't
block the event loop. Python's default thread pool limits how many run at once.
Cancelling `acompletion` stops waiting but doesn't stop a provider call already sent.
Cancelling or closing a stream while it waits for text returns at once; the request ends
when that read finishes.

## Usage and cost

`response.usage` describes the returned response. With fallback or escalation,
`response.aggregate_usage` and `response.attempts` cover the whole request.
Unknown token counts or costs stay `None` and are never treated as zero. Costs
come from configured prices and are estimates, not invoices.

If a model spends the whole output cap without writing any text, SmartRoute raises a
`ProviderError` rather than returning an empty answer. Raise
`router.constraints.expected_output_tokens` if you see it.

## Failures, fallback, and timeouts

An answer that arrives after the deadline is still returned, with
`execution_metadata["deadline_exceeded"]` set, since it has already been paid for. If
validation rejects every answer, `ValidationFailedError.content` holds the
highest-scoring one so your application can decide what to do.

Authentication errors and invalid requests never trigger fallback. When
`router.fallback.enabled` is true, only temporary failures (rate limits,
timeouts, 5xx, unavailable model, or a filtered, malformed, or interrupted reply) are
retried on another eligible model.
Retries respect provider restrictions, attempt limits, and the estimated cost
cap. Each attempt gets the time remaining in `router.request_timeout_seconds`,
capped by `router.fallback.attempt_timeout_seconds` when that is set. Set it if you
want a fallback after a timeout; otherwise a hung first attempt can use all the time.
The HTTP client enforces timeouts per I/O operation, so this is not a hard
wall-clock deadline.

The project's tests mock all providers; they make no live calls.
