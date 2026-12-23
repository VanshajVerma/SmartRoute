# Changelog

## 1.0.0 (2026-12-23)

- Added explainable routing, model constraints, configurable scoring, and
  optional evaluator-derived quality history and validation escalation.
- Added mock, OpenAI, and Ollama text completion adapters and optional SQLite
  request tracking.
- Added offline benchmark simulation and replay, with reproducible reports.
- Added a developer CLI and a local HTTP interface.

### Routing accuracy

- Reworked complexity scoring. Signals that didn't apply to a request used to dilute
  the score, so almost nothing reached the complex tier and 97 of the 100 sample
  prompts went to the cheapest model. Signals now accumulate, reasoning is graded,
  and more reasoning, systems, and math wording is recognized. Default weights changed.
- Words such as "rust" and "program" in everyday text no longer count as code.
- Added `datasets/routing_eval.jsonl` and `smartroute bench tiers`.
- Decision reasons now lead with the complexity tier and its strongest signals.
- A short follow-up ("continue", "now fix the second part") keeps the difficulty of the
  request it refers to instead of being scored alone.

### Added

- Streaming: `SmartRouter.stream`, `stream: true` over HTTP, and an optional `stream`
  method for custom adapters.
- Async methods: `aroute`, `acompletion`, and `astream`.
- `temperature` and `max_output_tokens` per request, also over HTTP.
- `router.retry` for retrying the same model after a rate limit or server error.
- `limit` and `offset` for `usage_records()`.

### Fixes and interface changes

- An answer that arrives after the deadline is returned and marked instead of discarded.
- `ValidationFailedError.content` holds the best rejected answer. If escalation fails
  with a provider error, this error is raised instead of the provider's.
- One unreadable usage record no longer makes the whole history unreadable.
- FastAPI and Uvicorn moved to the `server` extra.
- The bundled datasets ship with the package, so benchmark commands work anywhere.
- `router.fallback.enabled: true` now allows a second attempt by default. The previous
  default of one attempt meant fallback never ran.
- Added `router.fallback.attempt_timeout_seconds`, so a hung provider can't use up the
  time needed for a fallback.
- An empty reply caused by an exhausted output budget is now an error.
- The HTTP API returns `finish_reason` when it is `stop` or `length`.
- `smartroute route` no longer needs `--dry-run` and prints a short summary; use
  `--json` for the full decision.
- HTML benchmark reports have a summary table and no scripts. Plotly is no longer a
  dependency.
- Exported the main types and errors from `smartroute` and added `py.typed`.
- Updated the OpenAI example to current models.

### Hardening before release

- Prompts that only mention tools, images, APIs, or XML now execute as text
  instead of failing; inferred capability hints no longer block routing when
  no model matches them.
- Fixed quadratic-time analyzer patterns that let crafted input stall the API.
- A failed usage-record write is logged instead of replacing a paid response.
- OpenAI-compatible adapter: reuses one HTTP client, treats malformed 200
  responses and content-filtered replies as recoverable failures, and rejects
  truncated JSON-mode output.
- SQLite tracking: WAL mode, busy timeout, timestamp index, race-free schema
  migration, `~` expansion, and owner-only file permissions.
- API: case-insensitive bearer scheme, refuses to start with validation
  enabled, and does not count client disconnects as errors.
- Unknown provider adapters are rejected when the router is created.
- Clearer CLI errors for missing configuration or dataset files.
- Added `configs/openai.example.yaml` and a shorter README.

Costs are estimates, not invoices. The HTTP interface exposes only a documented
subset of OpenAI's API. See the documentation for security and limitations.
